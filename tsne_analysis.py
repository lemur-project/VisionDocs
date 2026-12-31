"""Shared t-SNE utilities used by tsne_analysis_musvit.py."""
from __future__ import annotations
import random
from pathlib import Path
from typing import Dict, Mapping, Sequence
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from embeddings_extractor import Triplets
from evaluation import EmbeddingSpace, MODALITIES

MODALITY_MARKERS = {"audio": "o", "image": "^", "score": "s"}

def set_global_seed(seed: int, deterministic: bool = False) -> None:
    """Sets the main random seeds used by the script."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True)
        except RuntimeError as exc:
            print(
                "Warning: deterministic PyTorch algorithms could not be fully "
                f"enabled: {exc}",
                flush=True,
            )


def triplets_to_space(triplets: Triplets) -> EmbeddingSpace:
    """Converts cached Triplets into an EmbeddingSpace without projection."""
    return EmbeddingSpace(
        embeddings={
            modality: np.asarray(getattr(triplets, modality))
            for modality in MODALITIES
        },
        labels=np.asarray(triplets.labels),
        ids=[str(value) for value in triplets.ids],
    )


def save_space(space: EmbeddingSpace, path: str | Path) -> None:
    """Saves an EmbeddingSpace to a compressed NPZ file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        path,
        audio=np.asarray(space.embeddings["audio"]),
        image=np.asarray(space.embeddings["image"]),
        score=np.asarray(space.embeddings["score"]),
        labels=np.asarray(space.labels),
        ids=np.asarray(space.ids, dtype=str),
    )


def load_space(path: str | Path) -> EmbeddingSpace:
    """Loads an EmbeddingSpace saved with save_space()."""
    path = Path(path)
    data = np.load(path, allow_pickle=False)

    required = {"audio", "image", "score", "labels", "ids"}
    missing = required - set(data.files)
    if missing:
        raise ValueError(f"Missing arrays in {path}: {sorted(missing)}")

    return EmbeddingSpace(
        embeddings={
            "audio": data["audio"],
            "image": data["image"],
            "score": data["score"],
        },
        labels=data["labels"],
        ids=[str(value) for value in data["ids"]],
    )


def validate_triplets_alignment(
    train_triplets: Triplets,
    val_triplets: Triplets,
    test_triplets: Triplets,
    name: str,
) -> None:
    """Basic checks before training a projection head."""
    for split_name, triplets in (
        ("train", train_triplets),
        ("val", val_triplets),
        ("test", test_triplets),
    ):
        n = len(triplets.labels)
        if len(triplets.ids) != n:
            raise ValueError(
                f"{name}/{split_name}: len(ids)={len(triplets.ids)} but "
                f"len(labels)={n}."
            )

        for modality in MODALITIES:
            matrix = np.asarray(getattr(triplets, modality))
            if matrix.ndim != 2:
                raise ValueError(
                    f"{name}/{split_name}/{modality}: expected a 2D matrix, "
                    f"got shape {matrix.shape}."
                )
            if len(matrix) != n:
                raise ValueError(
                    f"{name}/{split_name}/{modality}: found {len(matrix)} rows "
                    f"for {n} labels."
                )
            if not np.isfinite(matrix).all():
                raise ValueError(
                    f"{name}/{split_name}/{modality}: matrix contains NaN or inf."
                )


def get_id_to_index(space: EmbeddingSpace) -> Dict[str, int]:
    ids = [str(value) for value in space.ids]

    if len(ids) != len(set(ids)):
        duplicated = sorted({sample_id for sample_id in ids if ids.count(sample_id) > 1})
        raise ValueError(
            "An EmbeddingSpace contains duplicated IDs. Examples: "
            f"{duplicated[:5]}"
        )

    return {sample_id: index for index, sample_id in enumerate(ids)}


def validate_space(space: EmbeddingSpace, condition: str) -> None:
    n = len(space.labels)

    if len(space.ids) != n:
        raise ValueError(
            f"Condition {condition}: len(ids)={len(space.ids)} but "
            f"len(labels)={n}."
        )

    for modality in MODALITIES:
        if modality not in space.embeddings:
            raise ValueError(
                f"Condition {condition}: modality '{modality}' is missing."
            )

        matrix = np.asarray(space.embeddings[modality])
        if matrix.ndim != 2:
            raise ValueError(
                f"Condition {condition}/{modality}: expected 2D matrix, "
                f"got {matrix.shape}."
            )
        if len(matrix) != n:
            raise ValueError(
                f"Condition {condition}/{modality}: found {len(matrix)} rows "
                f"for {n} labels."
            )
        if not np.isfinite(matrix).all():
            raise ValueError(
                f"Condition {condition}/{modality}: contains NaN or inf."
            )


def collect_common_ids_by_label(
    spaces: Mapping[str, EmbeddingSpace],
    conditions: Sequence[str],
) -> Dict[int, list[str]]:
    requested_spaces = {condition: spaces[condition] for condition in conditions}

    for condition, space in requested_spaces.items():
        validate_space(space, condition)

    id_maps = {
        condition: get_id_to_index(space)
        for condition, space in requested_spaces.items()
    }

    common_ids = set.intersection(
        *(set(id_map.keys()) for id_map in id_maps.values())
    )

    if not common_ids:
        raise ValueError(
            f"No common IDs were found for conditions {list(conditions)}."
        )

    ids_by_label: Dict[int, list[str]] = {}

    for sample_id in sorted(common_ids):
        labels = []

        for condition, space in requested_spaces.items():
            index = id_maps[condition][sample_id]
            labels.append(int(space.labels[index]))

        if len(set(labels)) != 1:
            raise ValueError(
                f"Label mismatch for ID '{sample_id}' across conditions: "
                f"{dict(zip(conditions, labels))}"
            )

        ids_by_label.setdefault(labels[0], []).append(sample_id)

    return ids_by_label


def select_balanced_ids(
    spaces: Mapping[str, EmbeddingSpace],
    conditions: Sequence[str],
    n_classes: int,
    samples_per_class: int,
    seed: int,
    selected_labels: Sequence[int] | None = None,
) -> tuple[list[str], list[int], Dict[int, int]]:
    """Selects the same balanced sample set for every requested condition."""
    ids_by_label = collect_common_ids_by_label(spaces, conditions)
    availability = {
        int(label): len(ids)
        for label, ids in sorted(ids_by_label.items())
    }

    eligible_labels = [
        label
        for label, ids in ids_by_label.items()
        if len(ids) >= samples_per_class
    ]

    if selected_labels:
        chosen_labels = [int(label) for label in selected_labels]
        invalid = [label for label in chosen_labels if label not in eligible_labels]
        if invalid:
            raise ValueError(
                "The following requested labels do not have enough common "
                f"samples ({samples_per_class} required): {invalid}.\n"
                f"Availability: {availability}"
            )
    else:
        chosen_labels = sorted(
            eligible_labels,
            key=lambda label: (-len(ids_by_label[label]), label),
        )[:n_classes]

        if len(chosen_labels) < n_classes:
            raise ValueError(
                f"Only {len(chosen_labels)} classes have at least "
                f"{samples_per_class} common samples, but n_classes={n_classes}.\n"
                f"Availability: {availability}"
            )

    rng = np.random.default_rng(seed)
    selected_ids: list[str] = []

    for label in chosen_labels:
        candidates = np.asarray(sorted(ids_by_label[label]), dtype=object)
        sampled = rng.choice(
            candidates,
            size=samples_per_class,
            replace=False,
        )
        selected_ids.extend(sorted(str(value) for value in sampled))

    return selected_ids, chosen_labels, availability


def prepare_condition_points(
    space: EmbeddingSpace,
    selected_ids: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Turns each selected triplet into three points, one per modality."""
    id_to_index = get_id_to_index(space)

    missing = [sample_id for sample_id in selected_ids if sample_id not in id_to_index]
    if missing:
        raise ValueError(
            f"The space is missing {len(missing)} selected IDs. "
            f"Examples: {missing[:5]}"
        )

    indices = np.asarray([id_to_index[sample_id] for sample_id in selected_ids])
    sample_labels = np.asarray(space.labels)[indices].astype(int)

    matrices = []
    point_labels = []
    point_modalities = []
    point_ids = []

    expected_dim: int | None = None

    for modality in MODALITIES:
        matrix = np.asarray(
            space.embeddings[modality][indices],
            dtype=np.float32,
        )

        if expected_dim is None:
            expected_dim = matrix.shape[1]
        elif matrix.shape[1] != expected_dim:
            raise ValueError(
                "The three modalities must have the same dimensionality "
                f"within one condition. Found {expected_dim} and "
                f"{matrix.shape[1]}."
            )

        matrices.append(matrix)
        point_labels.extend(sample_labels.tolist())
        point_modalities.extend([modality] * len(selected_ids))
        point_ids.extend(selected_ids)

    joined = np.concatenate(matrices, axis=0)

    if not np.isfinite(joined).all():
        raise ValueError("The selected embedding matrix contains NaN or inf.")

    return (
        joined,
        np.asarray(point_labels, dtype=int),
        np.asarray(point_modalities),
        np.asarray(point_ids),
    )


def run_tsne(
    matrix: np.ndarray,
    seed: int = 42,
    perplexity: float = 30.0,
    pca_dimensions: int = 50,
    max_iter: int = 1500,
) -> tuple[np.ndarray, int]:
    """Runs PCA when useful and then t-SNE with Euclidean distance."""
    n_samples, n_features = matrix.shape

    if n_samples < 4:
        raise ValueError("At least four points are required for t-SNE.")
    if perplexity <= 0:
        raise ValueError("Perplexity must be positive.")
    if perplexity >= n_samples:
        raise ValueError(
            f"perplexity={perplexity} must be smaller than the number "
            f"of points ({n_samples})."
        )

    transformed = matrix
    used_pca_dimensions = n_features

    pca_components = min(pca_dimensions, n_features, n_samples - 1)
    if pca_components >= 2 and n_features > pca_components:
        print(
            f"Applying PCA: {n_features} -> {pca_components} dimensions",
            flush=True,
        )
        transformed = PCA(
            n_components=pca_components,
            random_state=seed,
        ).fit_transform(matrix)
        used_pca_dimensions = pca_components

    tsne_kwargs = {
        "n_components": 2,
        "perplexity": perplexity,
        "metric": "euclidean",
        "init": "pca",
        "learning_rate": "auto",
        "random_state": seed,
    }

    try:
        model = TSNE(**tsne_kwargs, max_iter=max_iter)
    except TypeError:
        # Compatibility with older versions of scikit-learn.
        model = TSNE(**tsne_kwargs, n_iter=max_iter)

    coordinates = model.fit_transform(transformed)
    return coordinates, used_pca_dimensions

