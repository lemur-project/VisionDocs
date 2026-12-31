"""Evaluation with a fixed training gallery, as described in WACVW 2027.

This is deliberately separate from the inherited within-split evaluation in
``evaluation.py`` so the old protocol cannot be confused with the paper's.
All reported metrics are fractions in [0, 1], not percentages.
"""
from __future__ import annotations

from itertools import combinations
import numpy as np
from sklearn.metrics import f1_score
from sklearn.neighbors import NearestNeighbors
from evaluation import EmbeddingSpace, MODALITIES, _knn_predict

K_VALUES = (1, 3, 5, 7, 9, 11, 13, 15)


def validate_splits(train, val, test):
    """Fail on incompatible class maps, empty splits, or overlapping IDs."""
    splits = (train, val, test)
    for name, split in zip(("train", "val", "test"), splits):
        if not len(split.ids) or len(split.ids) != len(split.labels):
            raise ValueError(f"Empty or misaligned {name} split")
        if len(set(split.ids)) != len(split.ids):
            raise ValueError(f"Duplicate IDs in {name} split")
        if not split.label_names:
            raise ValueError("Missing class mapping in cached embeddings; regenerate the old cache.")
        if {int(k): str(v) for k, v in split.label_names.items()} != {
            int(k): str(v) for k, v in train.label_names.items()
        }:
            raise ValueError(f"Class-index mapping differs for {name}; check the original partitions.")
        if not set(np.unique(split.labels)).issubset(split.label_names):
            raise ValueError(f"Unknown class index in {name} split")
        for modality in MODALITIES:
            matrix = getattr(split, modality)
            if matrix.ndim != 2 or matrix.shape != (len(split.ids), train.audio.shape[1]):
                raise ValueError(f"Unexpected embedding shape for {name}/{modality}: {matrix.shape}")
            if not np.isfinite(matrix).all():
                raise ValueError(f"Non-finite embedding in {name}/{modality}")
    for a, b in combinations(splits, 2):
        if set(a.ids) & set(b.ids):
            raise ValueError("Excerpt IDs overlap between partitions")


def _gallery(space: EmbeddingSpace, modalities):
    return (np.concatenate([space.embeddings[m] for m in modalities]),
            np.tile(space.labels, len(modalities)))


def _check_gallery(gallery, queries):
    if set(gallery.ids) & set(queries.ids):
        raise ValueError("Training gallery and queries must have disjoint excerpt IDs")


def classification(gallery: EmbeddingSpace, queries: EmbeddingSpace, k: int,
                   cross_modal: bool = False) -> dict:
    """Macro F1 by query modality, with full or cross-modal training gallery."""
    _check_gallery(gallery, queries)
    row = {}
    for modality in MODALITIES:
        modes = [m for m in MODALITIES if not cross_modal or m != modality]
        x, y = _gallery(gallery, modes)
        predictions = _knn_predict(queries.embeddings[modality], x, y, k)
        row[modality] = float(f1_score(queries.labels, predictions, average="macro", zero_division=0))
    row["avg"] = float(np.mean(list(row.values())))
    return row


def select_k(gallery: EmbeddingSpace, validation: EmbeddingSpace, ks=K_VALUES):
    """Choose k by mean macro F1 on validation, using the full training gallery.

    Ties are resolved by the first candidate (smallest k by default).
    """
    scores = {k: classification(gallery, validation, k)["avg"] for k in ks}
    return max(scores, key=scores.get), scores


def piece_retrieval(gallery: EmbeddingSpace, queries: EmbeddingSpace, ns=(5, 10)):
    """Top-N title retrieval against the complete training gallery."""
    _check_gallery(gallery, queries)
    x, y = _gallery(gallery, MODALITIES)
    nn = NearestNeighbors(n_neighbors=min(max(ns), len(y)), metric="euclidean").fit(x)
    retrieved = {m: y[nn.kneighbors(queries.embeddings[m], return_distance=False)] for m in MODALITIES}
    results = {}
    for n in ns:
        row = {m: float(np.mean(np.any(retrieved[m][:, :n] == queries.labels[:, None], axis=1)))
               for m in MODALITIES}
        row["avg"] = float(np.mean(list(row.values())))
        results[n] = row
    return results


def evaluate_category(gallery, validation, test, cross_modal=False):
    k, scores = select_k(gallery, validation)
    result = {"selected_k": k, "validation_macro_f1": scores,
              "full_gallery_macro_f1": classification(gallery, test, k)}
    if cross_modal:
        result["cross_modal_macro_f1"] = classification(gallery, test, k, cross_modal=True)
    return result
