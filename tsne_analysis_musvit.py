#!/usr/bin/env python3
"""
tsne_analysis_musvit.py
------------------------
Same kind of qualitative t-SNE analysis as tsne_analysis.py (independent
PCA+t-SNE per condition, ID-aligned balanced class selection, same plot
style), but built for the MusViT mixed-mode caches produced by
run_pipeline.py --variant musvit_frozen / musvit_finetuned.

Unlike the paper's A/B/C/D (which vary ALL THREE modalities together
between frozen and adapted), here only the IMAGE encoder changes between
the two conditions -- audio and score stay adapted (MERT/Wav2Vec2/Whisper +
GraphCodeBERT/RoBERTa/SentenceTransformer) in both. The four panels are:

    RAW_LP    : MusViT frozen (linear-probe)  + adapted audio/score, no projection
    PROJ_LP   : same encoders, after the shared projection head
    RAW_FT    : MusViT fully fine-tuned       + adapted audio/score, no projection
    PROJ_FT   : same encoders, after the shared projection head

Expected cache files (produced by run_pipeline.py --variant ...):
    {cache_root}/{dataset}_{label}_musvit_frozen/train_musvit_frozen.npz
    {cache_root}/{dataset}_{label}_musvit_frozen/val_musvit_frozen.npz
    {cache_root}/{dataset}_{label}_musvit_frozen/test_musvit_frozen.npz
    {cache_root}/{dataset}_{label}_musvit_finetuned/train_musvit_finetuned.npz
    {cache_root}/{dataset}_{label}_musvit_finetuned/val_musvit_finetuned.npz
    {cache_root}/{dataset}_{label}_musvit_finetuned/test_musvit_finetuned.npz

Example
-------
    python tsne_analysis_musvit.py \\
        --dataset triscore --label composer \\
        --cache_root cache \\
        --conditions RAW_LP PROJ_LP RAW_FT PROJ_FT \\
        --title "TriScore - Composer - MusViT LP vs FT" \\
        --output figures/tsne_triscore_composer_musvit.pdf
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D

from embeddings_extractor import Triplets, load_triplets
from evaluation import EmbeddingSpace, MODALITIES
from train_projection import ProjectionTrainConfig, compute_shared_embeddings, train_projection

# Reuse the well-tested building blocks from tsne_analysis.py instead of
# duplicating them.
from tsne_analysis import (
    set_global_seed,
    triplets_to_space,
    save_space,
    load_space,
    validate_triplets_alignment,
    select_balanced_ids,
    prepare_condition_points,
    run_tsne,
    MODALITY_MARKERS,
)


CONDITION_NAMES: Dict[str, str] = {
    "RAW_LP":  "MusViT frozen (LP), raw",
    "PROJ_LP": "MusViT frozen (LP), projected",
    "RAW_FT":  "MusViT fine-tuned, raw",
    "PROJ_FT": "MusViT fine-tuned, projected",
}
RAW_CONDITIONS = {"RAW_LP", "RAW_FT"}
PROJECTED_CONDITIONS = {"PROJ_LP", "PROJ_FT"}
CONDITION_TO_TAG = {
    "RAW_LP": "musvit_frozen", "PROJ_LP": "musvit_frozen",
    "RAW_FT": "musvit_finetuned", "PROJ_FT": "musvit_finetuned",
}

def save_selection_metadata(
    path: Path,
    conditions: Sequence[str],
    selected_ids: Sequence[str],
    selected_labels: Sequence[int],
    samples_per_class: int,
    availability: Mapping[int, int],
    seed: int,
    perplexity: float,
    pca_dimensions: int,
    max_iter: int,
    projection_config: ProjectionTrainConfig,
) -> None:
    from dataclasses import asdict

    payload = {
        "conditions": list(conditions),
        "condition_names": {
            condition: CONDITION_NAMES[condition]   # <- nuestro dict, no el de tsne_analysis
            for condition in conditions
        },
        "selected_labels": [int(l) for l in selected_labels],
        "samples_per_class": int(samples_per_class),
        "selected_ids": [str(s) for s in selected_ids],
        "class_availability_before_sampling": {
            str(label): int(count) for label, count in availability.items()
        },
        "tsne": {
            "seed": int(seed),
            "perplexity": float(perplexity),
            "metric": "euclidean",
            "init": "pca",
            "learning_rate": "auto",
            "pca_dimensions_requested": int(pca_dimensions),
            "max_iter": int(max_iter),
            "independent_fit_per_condition": True,
            "additional_l2_normalization": False,
        },
        "projection_config": asdict(projection_config),
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)


def variant_cache_dir(cache_root: Path, dataset: str, label: str, tag: str) -> Path:
    return cache_root / f"{dataset}_{label}_{tag}"


def require_file(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(
            f"Required cache file not found: {path}\n"
            "Run run_pipeline.py with the matching --variant first."
        )
    return path


def load_variant_split(cache_root: Path, dataset: str, label: str, tag: str, split: str) -> Triplets:
    cdir = variant_cache_dir(cache_root, dataset, label, tag)
    path = require_file(cdir / f"{split}_{tag}.npz")
    print(f"Loading {tag} {split} triplets: {path}", flush=True)
    return load_triplets(str(path))


def build_or_load_projected_space(
    condition: str,
    cache_root: Path,
    dataset: str,
    label: str,
    cfg: ProjectionTrainConfig,
    force_retrain: bool = False,
) -> EmbeddingSpace:
    tag = CONDITION_TO_TAG[condition]
    cdir = variant_cache_dir(cache_root, dataset, label, tag)
    output_path = cdir / f"tsne_space_{condition}.npz"

    if output_path.exists() and not force_retrain:
        print(f"Loading cached condition {condition}: {output_path}", flush=True)
        return load_space(output_path)

    train_triplets = load_variant_split(cache_root, dataset, label, tag, "train")
    val_triplets = load_variant_split(cache_root, dataset, label, tag, "val")
    test_triplets = load_variant_split(cache_root, dataset, label, tag, "test")

    validate_triplets_alignment(train_triplets, val_triplets, test_triplets, name=condition)

    num_classes = int(np.max(train_triplets.labels.astype(int))) + 1

    print(f"Training projection head for condition {condition} ({CONDITION_NAMES[condition]})...", flush=True)
    model = train_projection(train_triplets, val_triplets, num_classes=num_classes, cfg=cfg)
    projected = compute_shared_embeddings(model, test_triplets, device=cfg.device)

    space = EmbeddingSpace(
        embeddings={m: np.asarray(projected[m]) for m in MODALITIES},
        labels=np.asarray(test_triplets.labels),
        ids=[str(v) for v in test_triplets.ids],
    )
    save_space(space, output_path)
    print(f"Saved condition {condition}: {output_path}", flush=True)
    return space


def build_requested_spaces(
    cache_root: Path, dataset: str, label: str,
    conditions: Sequence[str], cfg: ProjectionTrainConfig,
    force_retrain: bool = False,
) -> Dict[str, EmbeddingSpace]:
    spaces: Dict[str, EmbeddingSpace] = {}
    raw_test_cache: Dict[str, Triplets] = {}

    for condition in dict.fromkeys(conditions):
        if condition in RAW_CONDITIONS:
            tag = CONDITION_TO_TAG[condition]
            if tag not in raw_test_cache:
                raw_test_cache[tag] = load_variant_split(cache_root, dataset, label, tag, "test")
            spaces[condition] = triplets_to_space(raw_test_cache[tag])
        elif condition in PROJECTED_CONDITIONS:
            spaces[condition] = build_or_load_projected_space(
                condition, cache_root, dataset, label, cfg, force_retrain=force_retrain,
            )
        else:
            raise ValueError(f"Unknown condition: {condition}")

    return spaces


def plot_comparison(
    spaces: Mapping[str, EmbeddingSpace],
    conditions: Sequence[str],
    selected_ids: Sequence[str],
    selected_labels: Sequence[int],
    output_path: Path,
    title: str,
    seed: int,
    perplexity: float,
    pca_dimensions: int,
    max_iter: int,
    point_size: float = 65.0,
    alpha: float = 0.85,
) -> Dict[str, int]:
    condition_results = {}
    used_pca_dimensions: Dict[str, int] = {}

    for condition in conditions:
        print(f"Preparing t-SNE for condition {condition}: {CONDITION_NAMES[condition]}", flush=True)
        matrix, labels, modalities, point_ids = prepare_condition_points(spaces[condition], selected_ids)
        print(f"  points={len(matrix)}, input_dim={matrix.shape[1]}, classes={len(np.unique(labels))}", flush=True)
        coordinates, pca_dim_used = run_tsne(matrix, seed=seed, perplexity=perplexity,
                                              pca_dimensions=pca_dimensions, max_iter=max_iter)
        used_pca_dimensions[condition] = pca_dim_used
        condition_results[condition] = {"coordinates": coordinates, "labels": labels, "modalities": modalities}

    n_conditions = len(conditions)
    n_columns = 2 if n_conditions > 1 else 1
    n_rows = int(np.ceil(n_conditions / n_columns))
    figure, axes = plt.subplots(n_rows, n_columns, figsize=(6.8 * n_columns, 5.8 * n_rows), squeeze=False)
    flat_axes = axes.flatten()

    cmap = plt.get_cmap("tab10" if len(selected_labels) <= 10 else "tab20")
    label_colors = {int(l): cmap(i % cmap.N) for i, l in enumerate(selected_labels)}

    for axis, condition in zip(flat_axes, conditions):
        result = condition_results[condition]
        for label in selected_labels:
            for modality in MODALITIES:
                mask = (result["labels"] == int(label)) & (result["modalities"] == modality)
                coords = result["coordinates"][mask]
                if len(coords) == 0:
                    continue
                axis.scatter(coords[:, 0], coords[:, 1], color=label_colors[int(label)],
                             marker=MODALITY_MARKERS[modality], s=point_size, alpha=alpha,
                             linewidths=0.25, edgecolors="none")
        # Sin título por panel (antes: axis.set_title(f"{condition}: ..."))
        axis.set_xlabel("t-SNE 1", fontsize=14); axis.set_ylabel("t-SNE 2", fontsize=14)
        axis.set_xticks([]); axis.set_yticks([])

    for axis in flat_axes[n_conditions:]:
        axis.set_visible(False)

    # Leyenda de modalidades (forma -> nombre), en negro/gris para no
    # confundirse con los colores de clase.
    modality_legend_handles = [
        Line2D([0], [0], marker=MODALITY_MARKERS[m], color="w",
               markerfacecolor="dimgray", markeredgecolor="none",
               markeredgewidth=1.0, markersize=12, linestyle="None",
               label=m.capitalize())
        for m in MODALITIES
    ]
    figure.legend(
        handles=modality_legend_handles,
        loc="lower center",
        ncol=len(MODALITIES),
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
        fontsize=14
    )

    if title:
        figure.suptitle(title, fontsize=15)
        figure.tight_layout(rect=(0, 0.04, 1, 0.95))
    else:
        figure.tight_layout(rect=(0, 0.04, 1, 1))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_path, png_path = output_path.with_suffix(".pdf"), output_path.with_suffix(".png")
    figure.savefig(pdf_path, dpi=300, bbox_inches="tight")
    figure.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved PDF: {pdf_path}\nSaved PNG: {png_path}", flush=True)
    return used_pca_dimensions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="t-SNE comparison of MusViT frozen (LP) vs fine-tuned (FT), raw and projected.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", required=True, choices=["triscore", "mtd"])
    parser.add_argument("--label", required=True, help="e.g. composer, instruments, title, ensemble")
    parser.add_argument("--cache_root", default="cache")
    parser.add_argument("--conditions", nargs="+", required=True,
                        choices=list(CONDITION_NAMES.keys()))
    parser.add_argument("--title", required=True)
    parser.add_argument("--output", required=True)

    parser.add_argument("--n_classes", type=int, default=6)
    parser.add_argument("--samples_per_class", type=int, default=50)
    parser.add_argument("--labels", nargs="*", type=int, default=None)

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--perplexity", type=float, default=30.0)
    parser.add_argument("--pca_dimensions", type=int, default=50)
    parser.add_argument("--tsne_max_iter", type=int, default=1500)
    parser.add_argument("--point_size", type=float, default=65.0)
    parser.add_argument("--alpha", type=float, default=0.85)

    parser.add_argument("--proj_dim", type=int, default=512)
    parser.add_argument("--hidden_dim", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--proj_batch_size", type=int, default=96)
    parser.add_argument("--max_epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--beta", type=float, default=0.9)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    parser.add_argument("--force_retrain", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if len(set(args.conditions)) != len(args.conditions):
        raise ValueError("--conditions must not contain duplicates.")
    if args.labels is not None and len(args.labels) == 0:
        args.labels = None

    set_global_seed(args.seed)

    projection_cfg = ProjectionTrainConfig(
        proj_dim=args.proj_dim, hidden_dim=args.hidden_dim, dropout=args.dropout,
        lr=args.lr, batch_size=args.proj_batch_size, max_epochs=args.max_epochs,
        patience=args.patience, beta=args.beta, device=args.device, seed=args.seed,
    )

    print("Conditions:", flush=True)
    for c in args.conditions:
        print(f"  {c}: {CONDITION_NAMES[c]}", flush=True)

    cache_root = Path(args.cache_root)
    spaces = build_requested_spaces(
        cache_root, args.dataset, args.label, args.conditions, projection_cfg,
        force_retrain=args.force_retrain,
    )

    selected_ids, selected_labels, availability = select_balanced_ids(
        spaces=spaces, conditions=args.conditions, n_classes=args.n_classes,
        samples_per_class=args.samples_per_class, seed=args.seed, selected_labels=args.labels,
    )
    print(f"Selected labels: {selected_labels}", flush=True)
    print(f"Selected {len(selected_ids)} triplets ({args.samples_per_class} per class).", flush=True)

    output_path = Path(args.output)
    metadata_path = output_path.with_name(f"{output_path.stem}_selection.json")
    save_selection_metadata(
        path=metadata_path, conditions=args.conditions, selected_ids=selected_ids,
        selected_labels=selected_labels, samples_per_class=args.samples_per_class,
        availability=availability, seed=args.seed, perplexity=args.perplexity,
        pca_dimensions=args.pca_dimensions, max_iter=args.tsne_max_iter,
        projection_config=projection_cfg,
    )

    used_pca = plot_comparison(
        spaces=spaces, conditions=args.conditions, selected_ids=selected_ids,
        selected_labels=selected_labels, output_path=output_path, title=args.title,
        seed=args.seed, perplexity=args.perplexity, pca_dimensions=args.pca_dimensions,
        max_iter=args.tsne_max_iter, point_size=args.point_size, alpha=args.alpha,
    )

    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    metadata["tsne"]["pca_dimensions_used_by_condition"] = {k: int(v) for k, v in used_pca.items()}
    metadata["condition_names"] = {c: CONDITION_NAMES[c] for c in args.conditions}
    metadata["note"] = (
        "Unlike the paper's A/B/C/D, only the IMAGE encoder changes between "
        "conditions here (MusViT LP vs FT); audio and score stay adapted "
        "(same checkpoints) in every condition."
    )
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"Saved selection metadata: {metadata_path}\nDone.", flush=True)


if __name__ == "__main__":
    main()