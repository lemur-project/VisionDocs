"""Workshop multimodal pipeline.

Default: extract normalized and padded triplets for the selected visual
variant, train a shared projector, and evaluate against the training gallery
with validation-selected k. The inherited within-split evaluation is available
only via --legacy_protocol for auditing historical results.

Run once per dataset/target/variant. See README.md for launch scripts.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from paper_evaluation import evaluate_category, piece_retrieval, validate_splits

from embeddings_extractor import extract_triplets, save_triplets, load_triplets, Triplets
from selected_configs import get_selected_configs, get_custom_configs
from train_projection import ProjectionTrainConfig, train_projection, compute_shared_embeddings
from evaluation import (
    EmbeddingSpace,
    full_classification_table,
    cross_modal_exclusion_table,
    piece_retrieval_table,
    neighbor_modality_composition,
    improvement_over_baseline,
    three_way_classification_ablation,
    print_gain_summary,
    MODALITIES,
)


# --------------------------------------------------------------------- #
# Logging utilities
# --------------------------------------------------------------------- #

def log(msg: str):
    """Simple timestamped logger."""
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def log_section(title: str):
    print("\n" + "=" * 80, flush=True)
    log(title)
    print("=" * 80, flush=True)


def describe_triplets(name: str, triplets: Triplets):
    log(f"{name} triplets summary:")
    log(f"  samples: {len(triplets.labels)}")
    log(f"  labels shape: {triplets.labels.shape}")
    log(f"  ids: {len(triplets.ids)}")

    for m in MODALITIES:
        emb = getattr(triplets, m)
        log(f"  {m} embeddings shape: {emb.shape}")

    unique_labels = np.unique(triplets.labels)
    log(f"  unique labels/classes: {len(unique_labels)}")


def describe_space(name: str, space: EmbeddingSpace):
    log(f"{name} summary:")
    log(f"  samples: {len(space.labels)}")
    log(f"  labels shape: {space.labels.shape}")
    log(f"  ids: {len(space.ids)}")

    for m in MODALITIES:
        log(f"  {m} embeddings shape: {space.embeddings[m].shape}")


# --------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------- #

def _triplets_to_space(triplets: Triplets) -> EmbeddingSpace:
    return EmbeddingSpace(
        embeddings={m: getattr(triplets, m) for m in MODALITIES},
        labels=triplets.labels,
        ids=triplets.ids,
    )
    
def _split_mixed_variant(mixed_cfg: dict):
    """mixed_cfg: {modality: (SelectedEncoderConfig, mode)} -> (cfgs, modes)"""
    cfgs = {m: v[0] for m, v in mixed_cfg.items()}
    modes = {m: v[1] for m, v in mixed_cfg.items()}
    return cfgs, modes

def get_or_extract(dataset, label_type, partition, cache_dir, device, batch_size,
                    encoder_mode="adapted", cfgs_override=None, cache_tag=None) -> Triplets:
    """
    encoder_mode: "adapted" | "frozen" | dict{modality: "adapted"|"frozen"}.
    cache_tag: explicit cache-filename suffix. Required when encoder_mode
    is a per-modality dict (mixed mode), since there's no single string to
    derive a suffix from automatically. If None and encoder_mode is a
    plain string, falls back to the original behavior.
    """
    if cache_tag is not None:
        cache_suffix = f"_{cache_tag}"
    elif isinstance(encoder_mode, dict):
        raise ValueError("cache_tag is required when encoder_mode is a per-modality dict.")
    else:
        cache_suffix = "" if encoder_mode == "adapted" else f"_{encoder_mode}"

    cache_path = os.path.join(cache_dir, f"{partition}{cache_suffix}.npz")

    log_section(f"Preparing partition: {partition} (encoder_mode={encoder_mode}, cache_tag={cache_tag})")

    if os.path.exists(cache_path):
        log(f"Cache found. Loading cached triplets from: {cache_path}")
        start = time.time()
        triplets = load_triplets(cache_path)
        log(f"Loaded cached triplets in {time.time() - start:.2f}s")
        describe_triplets(partition, triplets)
        return triplets

    log(f"No cache found for partition '{partition}'. Extracting embeddings...")
    cfgs = cfgs_override if cfgs_override is not None else get_selected_configs(dataset, label_type)
    log(f"Loaded encoder configs: {cfgs}")

    start = time.time()
    triplets = extract_triplets(
        ds_name=dataset, label_type=label_type, partition=partition,
        encoder_cfgs=cfgs, device=device, batch_size=batch_size,
        encoder_mode=encoder_mode,
    )
    log(f"Extraction finished for '{partition}' in {time.time() - start:.2f}s")

    describe_triplets(partition, triplets)
    log(f"Saving triplets to: {cache_path}")
    save_triplets(triplets, cache_path)
    return triplets

def select_best_k(
    space_val: EmbeddingSpace,
    ks=(1, 3, 5, 7, 9, 11, 13, 15),
    average: str = "macro",
) -> int:
    """
    Selects k on the validation split by averaging same-modality F1
    across the three query modalities.

    By default, k is selected using macro F1.
    """
    from evaluation import knn_classification_f1

    log_section(f"Selecting best k on validation split using {average} F1")

    best_k, best_score = ks[0], -1.0

    for k in ks:
        log(f"Testing k={k}...")

        scores = []
        for m in MODALITIES:
            score = knn_classification_f1(
                space_val,
                m,
                [m],
                k,
                average=average,
            )
            scores.append(score)
            log(f"  modality={m}, {average} F1={score:.4f}")

        avg = float(np.mean(scores))
        log(f"  average {average} F1 for k={k}: {avg:.4f}")

        if avg > best_score:
            best_score, best_k = avg, k
            log(f"  New best k: {best_k} with avg {average} F1={best_score:.4f}")

    log(f"Selected k={best_k} with validation avg {average} F1={best_score:.4f}")
    return best_k


def compute_gain_for_classification(
    baseline_table,
    projected_table,
):
    """
    Computes gain over baseline using the SAME-MODALITY diagonal for BOTH
    baseline and projected tables (TriScore's own convention: "the absolute
    improvement over the corresponding unimodal pre-trained baseline, i.e.,
    the same-modality diagonal").
    """
    baseline_row = {m: baseline_table[m][m] for m in MODALITIES}
    projected_row = {m: projected_table[m][m] for m in MODALITIES}

    # "avg" reported here mirrors Table 5's Avg. column, i.e. the
    # combined-gallery average, not the mean of the three diagonals.
    baseline_row["avg"] = baseline_table["combined"]["avg"]
    projected_row["avg"] = projected_table["combined"]["avg"]

    return improvement_over_baseline(baseline_row, projected_row)


# --------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------- #

def run_paper_evaluation(args, train, val, test):
    """Paper protocol: separate train gallery; val for k; test for reporting."""
    from dataclasses import asdict
    import torch
    from tsne_analysis import save_space

    cfg = ProjectionTrainConfig(proj_dim=args.proj_dim, batch_size=args.proj_batch_size,
                                max_epochs=args.max_epochs, patience=args.patience,
                                device=args.device, validation_metric="accuracy")
    results = {"dataset": args.dataset, "label_type": args.label_type,
               "variant": args.variant or "paligemma_reference",
               "protocol": "train_gallery", "metric_scale": "fraction",
               "split_sizes": {"train": len(train.ids), "val": len(val.ids), "test": len(test.ids)},
               "projection_config": asdict(cfg)}
    if args.label_type != "title" and not args.skip_baseline:
        results["raw"] = evaluate_category(*map(_triplets_to_space, (train, val, test)))
    model = train_projection(train, val, len(train.label_names), cfg)
    spaces = [EmbeddingSpace(compute_shared_embeddings(model, split, args.device),
                            split.labels, split.ids) for split in (train, val, test)]
    if args.label_type == "title":
        results["piece_retrieval"] = piece_retrieval(spaces[0], spaces[2])
    else:
        results["projected"] = evaluate_category(*spaces, cross_modal=True)
    torch.save({"state_dict": model.state_dict(), "config": asdict(cfg),
                "input_dim": train.audio.shape[1], "num_classes": len(train.label_names)},
               os.path.join(args.cache_dir, "projection.pt"))
    tags = {"musvit_frozen": "PROJ_LP", "musvit_finetuned": "PROJ_FT"}
    if args.variant in tags:
        save_space(spaces[2], os.path.join(args.cache_dir, f"tsne_space_{tags[args.variant]}.npz"))
    path = os.path.join(args.cache_dir, "results.json")
    with open(path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)
    print(json.dumps(results, indent=2))
    log(f"Saved paper-protocol results to {path}")
    return results


def main():
    total_start = time.time()

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["triscore", "mtd"])
    parser.add_argument("--label_type", required=True)
    parser.add_argument("--cache_dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--extract_batch_size", type=int, default=4)
    parser.add_argument("--proj_batch_size", type=int, default=96)
    parser.add_argument("--proj_dim", type=int, default=512)
    parser.add_argument("--max_epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)

    parser.add_argument(
        "--skip_baseline",
        action="store_true",
        help="Skip computing the raw unprojected (adapted-encoder) baseline table.",
    )

    parser.add_argument(
        "--three_way_ablation",
        action="store_true",
        help=(
            "Also extract triplets with FROZEN/linear-probe encoders (T), "
            "train a projection head on them, and compute the three-way "
            "ablation (raw frozen / frozen+projected / finetuned+projected). "
            "Requires the '-lp-best.ckpt' checkpoints to exist on disk — "
            "verify the checkpoint paths in selected_configs.py."
        ),
    )

    parser.add_argument(
        "--verbose_eval",
        action="store_true",
        help="Print progress inside slow retrieval/composition evaluation loops.",
    )

    parser.add_argument(
        "--eval_log_every",
        type=int,
        default=100,
        help="Print progress every N queries when --verbose_eval is enabled.",
    )
    
    parser.add_argument(
        "--variant",
        default=None,
        help=(
            "If set, uses a CUSTOM (modality -> (cfg, mode)) variant from "
            "selected_configs.py instead of the paper's SELECTED table."
        ),
    )

    parser.add_argument("--legacy_protocol", action="store_true",
                        help="Use the inherited within-split gallery and macro-F1 projection stopping. Not the protocol described in WACVW 2027.")
    args = parser.parse_args()
    if args.three_way_ablation and not args.legacy_protocol:
        parser.error("--three_way_ablation is legacy-only. Run each MuSViT variant separately for the paper.")
    if args.dataset == "triscore" and args.label_type not in {"composer", "instruments", "title"}:
        parser.error("Invalid TriScore target.")
    if args.dataset == "mtd" and args.label_type not in {"composer", "instruments", "ensemble"}:
        parser.error("Invalid MTD target.")

    log_section("Pipeline started")
    log(f"Arguments: {vars(args)}")

    os.makedirs(args.cache_dir, exist_ok=True)
    log(f"Cache directory ready: {args.cache_dir}")

    # ---------------- 1. Extract embeddings with adapted encoders ----------------
    log_section("Step 1/9: Loading or extracting triplets")

    cfgs_override, mode_override, cache_tag = None, "adapted", None
    if args.variant:
        mixed_cfg = get_custom_configs(args.dataset, args.label_type, args.variant)
        cfgs_override, mode_override = _split_mixed_variant(mixed_cfg)
        cache_tag = args.variant
        log(f"Using CUSTOM variant '{args.variant}': cfgs={cfgs_override} modes={mode_override}")

    train_triplets = get_or_extract(
        args.dataset, args.label_type, "train", args.cache_dir,
        args.device, args.extract_batch_size,
        encoder_mode=mode_override, cfgs_override=cfgs_override, cache_tag=cache_tag,
    )
    val_triplets = get_or_extract(
        args.dataset, args.label_type, "val", args.cache_dir,
        args.device, args.extract_batch_size,
        encoder_mode=mode_override, cfgs_override=cfgs_override, cache_tag=cache_tag,
    )
    test_triplets = get_or_extract(
        args.dataset, args.label_type, "test", args.cache_dir,
        args.device, args.extract_batch_size,
        encoder_mode=mode_override, cfgs_override=cfgs_override, cache_tag=cache_tag,
    )

    if not args.legacy_protocol:
        validate_splits(train_triplets, val_triplets, test_triplets)
        return run_paper_evaluation(args, train_triplets, val_triplets, test_triplets)

    num_classes = int(train_triplets.labels.max()) + 1
    log(f"Detected number of classes from train labels: {num_classes}")

    results = {
        "dataset": args.dataset,
        "label_type": args.label_type,
        "protocol": "legacy_within_split",
        "config": {
            "device": args.device,
            "extract_batch_size": args.extract_batch_size,
            "proj_batch_size": args.proj_batch_size,
            "proj_dim": args.proj_dim,
            "max_epochs": args.max_epochs,
            "patience": args.patience,
        },
    }

    # ---------------- 2. Optional raw-embedding baseline ----------------
    if not args.skip_baseline:
        log_section("Step 2/9: Computing raw embedding baseline (adapted encoders, unprojected)")

        test_space_raw = _triplets_to_space(test_triplets)
        val_space_raw = _triplets_to_space(val_triplets)

        describe_space("Validation raw embedding space", val_space_raw)
        describe_space("Test raw embedding space", test_space_raw)

        best_k_baseline = select_best_k(val_space_raw, average="macro")
        results["baseline_k"] = best_k_baseline

        log("Computing baseline classification table with macro F1...")
        start = time.time()
        results["baseline_classification_macro"] = full_classification_table(
            test_space_raw,
            best_k_baseline,
            average="macro",
        )
        log(f"Baseline macro F1 classification finished in {time.time() - start:.2f}s")

        log("Computing baseline classification table with weighted F1...")
        start = time.time()
        results["baseline_classification_weighted"] = full_classification_table(
            test_space_raw,
            best_k_baseline,
            average="weighted",
        )
        log(f"Baseline weighted F1 classification finished in {time.time() - start:.2f}s")

        print("\n=== Baseline classification: macro F1 ===", flush=True)
        print(json.dumps(results["baseline_classification_macro"], indent=2), flush=True)

        print("\n=== Baseline classification: weighted F1 ===", flush=True)
        print(json.dumps(results["baseline_classification_weighted"], indent=2), flush=True)

    else:
        log_section("Step 2/9: Skipping raw embedding baseline")
        log("--skip_baseline was enabled.")

    # ---------------- 3. Train shared projection head ----------------
    log_section("Step 3/9: Training shared projection head")

    train_cfg = ProjectionTrainConfig(
        proj_dim=args.proj_dim,
        batch_size=args.proj_batch_size,
        max_epochs=args.max_epochs,
        patience=args.patience,
        device=args.device,
        validation_metric="macro_f1",
    )

    log(f"Projection training config: {train_cfg}")

    start = time.time()
    model = train_projection(train_triplets, val_triplets, num_classes, train_cfg)
    log(f"Projection training finished in {time.time() - start:.2f}s")

    # ---------------- 4. Compute shared embeddings H for val/test ----------------
    log_section("Step 4/9: Computing projected/shared embeddings")

    log("Computing shared embeddings for validation split...")
    start = time.time()
    val_h = compute_shared_embeddings(model, val_triplets, args.device)
    log(f"Validation shared embeddings computed in {time.time() - start:.2f}s")

    for m in MODALITIES:
        log(f"  val_h[{m}] shape: {val_h[m].shape}")

    log("Computing shared embeddings for test split...")
    start = time.time()
    test_h = compute_shared_embeddings(model, test_triplets, args.device)
    log(f"Test shared embeddings computed in {time.time() - start:.2f}s")

    for m in MODALITIES:
        log(f"  test_h[{m}] shape: {test_h[m].shape}")

    val_space = EmbeddingSpace(
        embeddings=val_h,
        labels=val_triplets.labels,
        ids=val_triplets.ids,
    )

    test_space = EmbeddingSpace(
        embeddings=test_h,
        labels=test_triplets.labels,
        ids=test_triplets.ids,
    )

    describe_space("Validation projected embedding space", val_space)
    describe_space("Test projected embedding space", test_space)

    # ---------------- 5. Select k on validation, evaluate on test ----------------
    log_section("Step 5/9: Selecting k and evaluating projected classification")

    best_k = select_best_k(val_space, average="macro")
    results["selected_k"] = best_k

    log(f"Selected k={best_k} for projected space")

    log("Computing projected classification table with macro F1...")
    start = time.time()
    results["projected_classification_macro"] = full_classification_table(
        test_space,
        best_k,
        average="macro",
    )
    log(f"Projected macro F1 classification finished in {time.time() - start:.2f}s")

    log("Computing projected classification table with weighted F1...")
    start = time.time()
    results["projected_classification_weighted"] = full_classification_table(
        test_space,
        best_k,
        average="weighted",
    )
    log(f"Projected weighted F1 classification finished in {time.time() - start:.2f}s")

    print("\n=== Final multimodal embedding space: classification, macro F1 ===", flush=True)
    print(json.dumps(results["projected_classification_macro"], indent=2), flush=True)

    print("\n=== Final multimodal embedding space: classification, weighted F1 ===", flush=True)
    print(json.dumps(results["projected_classification_weighted"], indent=2), flush=True)

    if not args.skip_baseline:
        log("Computing macro F1 improvement over baseline...")
        results["gain_over_baseline_macro"] = compute_gain_for_classification(
            results["baseline_classification_macro"],
            results["projected_classification_macro"],
        )

        log("Computing weighted F1 improvement over baseline...")
        results["gain_over_baseline_weighted"] = compute_gain_for_classification(
            results["baseline_classification_weighted"],
            results["projected_classification_weighted"],
        )

        print("\n=== Gain over baseline: macro F1 ===", flush=True)
        print(json.dumps(results["gain_over_baseline_macro"], indent=2), flush=True)

        print("\n=== Gain over baseline: weighted F1 ===", flush=True)
        print(json.dumps(results["gain_over_baseline_weighted"], indent=2), flush=True)

    # ---------------- 6. Piece / title retrieval ----------------
    log_section("Step 6/9: Computing piece retrieval")

    log("Computing piece retrieval Top-N table...")
    start = time.time()
    results["piece_retrieval"] = piece_retrieval_table(
        test_space,
        ns=(5, 10),
        verbose=args.verbose_eval,
        log_every=args.eval_log_every,
    )
    log(f"Piece retrieval finished in {time.time() - start:.2f}s")

    print("\n=== Piece retrieval Top-N ===", flush=True)
    print(json.dumps(results["piece_retrieval"], indent=2), flush=True)

    # ---------------- 7. Cross-modal exclusion ----------------
    log_section("Step 7/9: Computing cross-modal exclusion")

    log("Computing cross-modal exclusion table with macro F1...")
    start = time.time()
    results["cross_modal_exclusion_macro"] = cross_modal_exclusion_table(
        test_space,
        best_k,
        average="macro",
    )
    log(f"Cross-modal exclusion macro F1 finished in {time.time() - start:.2f}s")

    log("Computing cross-modal exclusion table with weighted F1...")
    start = time.time()
    results["cross_modal_exclusion_weighted"] = cross_modal_exclusion_table(
        test_space,
        best_k,
        average="weighted",
    )
    log(f"Cross-modal exclusion weighted F1 finished in {time.time() - start:.2f}s")

    print("\n=== Cross-modal exclusion: macro F1 ===", flush=True)
    print(json.dumps(results["cross_modal_exclusion_macro"], indent=2), flush=True)

    print("\n=== Cross-modal exclusion: weighted F1 ===", flush=True)
    print(json.dumps(results["cross_modal_exclusion_weighted"], indent=2), flush=True)

    # ---------------- 8. Neighbor modality composition ----------------
    log_section("Step 8/9: Computing neighbor modality composition")

    log("Computing neighbor modality composition with all modalities...")
    start = time.time()
    results["neighbor_composition_full"] = neighbor_modality_composition(
        test_space,
        k=5,
        exclude_query_modality=False,
        verbose=args.verbose_eval,
        log_every=args.eval_log_every,
    )
    log(f"Full neighbor composition finished in {time.time() - start:.2f}s")

    log("Computing neighbor modality composition with query modality excluded...")
    start = time.time()
    results["neighbor_composition_exclusion"] = neighbor_modality_composition(
        test_space,
        k=5,
        exclude_query_modality=True,
        verbose=args.verbose_eval,
        log_every=args.eval_log_every,
    )
    log(f"Exclusion neighbor composition finished in {time.time() - start:.2f}s")

    print("\n=== Neighbor modality composition, k=5, full ===", flush=True)
    print(json.dumps(results["neighbor_composition_full"], indent=2), flush=True)

    print("\n=== Neighbor modality composition, k=5, excluding query modality ===", flush=True)
    print(json.dumps(results["neighbor_composition_exclusion"], indent=2), flush=True)

    # ---------------- 8b. Optional: three-way ablation (raw / frozen+proj / finetuned+proj) ----------------
    if args.three_way_ablation:
        log_section("Step 8b: Three-way ablation (raw frozen / frozen+projected / finetuned+projected)")

        log("Loading or extracting FROZEN (linear-probe) triplets...")
        frozen_train_triplets = get_or_extract(
            args.dataset, args.label_type, "train", args.cache_dir,
            args.device, args.extract_batch_size, encoder_mode="frozen",
        )
        frozen_val_triplets = get_or_extract(
            args.dataset, args.label_type, "val", args.cache_dir,
            args.device, args.extract_batch_size, encoder_mode="frozen",
        )
        frozen_test_triplets = get_or_extract(
            args.dataset, args.label_type, "test", args.cache_dir,
            args.device, args.extract_batch_size, encoder_mode="frozen",
        )

        log("Training projection head on FROZEN encoders...")
        start = time.time()
        frozen_model = train_projection(
            frozen_train_triplets, frozen_val_triplets, num_classes, train_cfg
        )
        log(f"Frozen projection training finished in {time.time() - start:.2f}s")

        frozen_val_h = compute_shared_embeddings(frozen_model, frozen_val_triplets, args.device)
        frozen_test_h = compute_shared_embeddings(frozen_model, frozen_test_triplets, args.device)

        frozen_val_space = EmbeddingSpace(
            embeddings=frozen_val_h, labels=frozen_val_triplets.labels, ids=frozen_val_triplets.ids,
        )
        frozen_test_space = EmbeddingSpace(
            embeddings=frozen_test_h, labels=frozen_test_triplets.labels, ids=frozen_test_triplets.ids,
        )
        raw_frozen_space = _triplets_to_space(frozen_test_triplets)

        describe_space("Frozen validation projected embedding space", frozen_val_space)
        describe_space("Frozen test projected embedding space", frozen_test_space)
        describe_space("Raw frozen (unprojected) test embedding space", raw_frozen_space)

        # Reuse the same k selected for the finetuned+projected space (Step 5)
        # so the three conditions are compared at the same k.
        log(f"Using k={best_k} (selected in Step 5) for the three-way ablation")

        results["three_way_ablation_macro"] = three_way_classification_ablation(
            raw_frozen_space, frozen_test_space, test_space, k=best_k, average="macro",
        )

        print("\n=== Three-way ablation, combined gallery, macro F1, k={} ===".format(best_k), flush=True)
        print_gain_summary(results["three_way_ablation_macro"]["combined"],
                            title=f"{args.dataset}/{args.label_type} — combined gallery, k={best_k}")

    # ---------------- 9. Save everything ----------------
    log_section("Step 9/9: Saving results")

    out_path = os.path.join(args.cache_dir, "legacy_results.json")
    log(f"Saving results to: {out_path}")

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    log(f"All results saved to {out_path}")
    log(f"Pipeline finished in {time.time() - total_start:.2f}s")

    print(f"\n✅ All results saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()