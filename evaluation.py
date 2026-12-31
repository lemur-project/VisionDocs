"""
evaluation.py
--------------
Evaluation protocol for the shared multimodal embedding space.

Supports:
    - kNN classification with configurable F1 averaging:
      macro / weighted / micro, etc.
    - Piece / title retrieval Top-N accuracy.
    - Cross-modal exclusion.
    - Neighbor modality composition.
    - Three-way ablation (raw / frozen+projected / finetuned+projected).

All functions operate on numpy arrays, so they can evaluate either:
    - raw unprojected embeddings
    - projected multimodal embeddings
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
from sklearn.metrics import f1_score
from sklearn.neighbors import NearestNeighbors

MODALITIES = ("audio", "image", "score")


@dataclass
class EmbeddingSpace:
    """One query-ready embedding space."""
    embeddings: Dict[str, np.ndarray]   # modality -> [N, d]
    labels: np.ndarray                  # [N]
    ids: List[str]                      # [N]


# --------------------------------------------------------------------- #
# kNN classification
# --------------------------------------------------------------------- #

def _knn_predict(
    query: np.ndarray,
    gallery: np.ndarray,
    gallery_labels: np.ndarray,
    k: int,
) -> np.ndarray:
    k = min(k, len(gallery))
    nn = NearestNeighbors(n_neighbors=k, metric="euclidean").fit(gallery)
    _, idxs = nn.kneighbors(query)

    neighbor_labels = gallery_labels[idxs]  # [Nq, k]

    preds = np.array([
        np.bincount(row.astype(int)).argmax()
        for row in neighbor_labels
    ])

    return preds


def knn_classification_f1(
    space: EmbeddingSpace,
    query_modality: str,
    gallery_modalities: List[str],
    k: int,
    exclude_query_indices_from_gallery: bool = True,
    average: str = "macro",
) -> float:
    """
    F1 for kNN classification.

    Parameters
    ----------
    average:
        Passed directly to sklearn.metrics.f1_score.
        Useful values: "macro", "weighted", "micro".
    """
    query = space.embeddings[query_modality]
    query_labels = space.labels

    gallery_parts = []
    gallery_labels_parts = []

    for m in gallery_modalities:
        gallery_parts.append(space.embeddings[m])
        gallery_labels_parts.append(space.labels)

    gallery = np.concatenate(gallery_parts, axis=0)
    gallery_labels = np.concatenate(gallery_labels_parts, axis=0)

    if not exclude_query_indices_from_gallery or query_modality not in gallery_modalities:
        preds = _knn_predict(query, gallery, gallery_labels, k)
        return f1_score(query_labels, preds, average=average, zero_division=0)

    # Leave-one-out when the query modality is also in the gallery.
    n = len(query_labels)
    offset = gallery_modalities.index(query_modality) * n

    preds = np.zeros(n, dtype=gallery_labels.dtype)

    for i in range(n):
        mask = np.ones(len(gallery_labels), dtype=bool)
        mask[offset + i] = False

        pred = _knn_predict(
            query[i:i + 1],
            gallery[mask],
            gallery_labels[mask],
            k,
        )

        preds[i] = pred[0]

    return f1_score(query_labels, preds, average=average, zero_division=0)


def sweep_k_classification(
    space: EmbeddingSpace,
    query_modality: str,
    gallery_modalities: List[str],
    ks: Tuple[int, ...] = (1, 3, 5, 7, 9, 11, 13, 15),
    average: str = "macro",
) -> Dict[int, float]:
    return {
        k: knn_classification_f1(
            space,
            query_modality,
            gallery_modalities,
            k,
            average=average,
        )
        for k in ks
    }


def full_classification_table(
    space: EmbeddingSpace,
    k: int,
    average: str = "macro",
) -> Dict[str, Dict[str, float]]:
    """
    Table-style kNN classification.

    Rows:
        gallery modality: audio / image / score / combined

    Columns:
        query modality: audio / image / score / avg
    """
    table = {}

    for gallery_m in list(MODALITIES) + ["combined"]:
        gallery_mods = list(MODALITIES) if gallery_m == "combined" else [gallery_m]

        row = {}
        for query_m in MODALITIES:
            row[query_m] = knn_classification_f1(
                space,
                query_m,
                gallery_mods,
                k,
                average=average,
            )

        row["avg"] = float(np.mean(list(row.values())))
        table[gallery_m] = row

    return table


def full_classification_tables_macro_weighted(
    space: EmbeddingSpace,
    k: int,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """
    Convenience wrapper that returns both macro and weighted F1 tables.
    """
    return {
        "macro": full_classification_table(space, k, average="macro"),
        "weighted": full_classification_table(space, k, average="weighted"),
    }


# --------------------------------------------------------------------- #
# Cross-modal exclusion
# --------------------------------------------------------------------- #

def cross_modal_exclusion_table(
    space: EmbeddingSpace,
    k: int,
    average: str = "macro",
) -> Dict[str, Dict[str, Optional[float]]]:
    """
    For each query modality, evaluate kNN classification using only the
    other modalities as gallery.
    """
    table = {}

    for gallery_m in list(MODALITIES) + ["combined"]:
        row = {}

        for query_m in MODALITIES:
            if gallery_m == "combined":
                gallery_mods = [m for m in MODALITIES if m != query_m]

            elif gallery_m == query_m:
                row[query_m] = None
                continue

            else:
                gallery_mods = [gallery_m]

            row[query_m] = knn_classification_f1(
                space,
                query_m,
                gallery_mods,
                k,
                exclude_query_indices_from_gallery=False,
                average=average,
            )

        valid_vals = [v for v in row.values() if v is not None]
        row["avg"] = float(np.mean(valid_vals)) if valid_vals else None

        table[gallery_m] = row

    return table


def cross_modal_exclusion_tables_macro_weighted(
    space: EmbeddingSpace,
    k: int,
) -> Dict[str, Dict[str, Dict[str, Optional[float]]]]:
    """
    Convenience wrapper that returns both macro and weighted F1
    cross-modal exclusion tables.
    """
    return {
        "macro": cross_modal_exclusion_table(space, k, average="macro"),
        "weighted": cross_modal_exclusion_table(space, k, average="weighted"),
    }


# --------------------------------------------------------------------- #
# Piece / title retrieval
# --------------------------------------------------------------------- #

def piece_retrieval_topn(
    space: EmbeddingSpace,
    query_modality: str,
    gallery_modalities: List[str],
    n: int,
    exclude_query_indices_from_gallery: bool = True,
    verbose: bool = False,
    log_every: int = 100,
) -> float:
    """
    A query is counted correct if at least one of its top-N nearest gallery
    neighbors shares the same label.
    """
    query = space.embeddings[query_modality]
    query_labels = space.labels

    gallery_parts = []
    gallery_labels_parts = []

    for m in gallery_modalities:
        gallery_parts.append(space.embeddings[m])
        gallery_labels_parts.append(space.labels)

    gallery = np.concatenate(gallery_parts, axis=0)
    gallery_labels = np.concatenate(gallery_labels_parts, axis=0)

    n_query = len(query_labels)
    n_per_modality = len(space.labels)

    correct = 0

    for i in range(n_query):
        if verbose and (i % log_every == 0 or i == n_query - 1):
            print(
                f"[piece_retrieval_topn] query_modality={query_modality}, "
                f"Top-{n}, processed {i + 1}/{n_query}",
                flush=True,
            )

        mask = np.ones(len(gallery_labels), dtype=bool)

        if exclude_query_indices_from_gallery and query_modality in gallery_modalities:
            offset = gallery_modalities.index(query_modality) * n_per_modality
            mask[offset + i] = False

        g = gallery[mask]
        g_labels = gallery_labels[mask]

        topn = min(n, len(g))

        nn = NearestNeighbors(n_neighbors=topn, metric="euclidean").fit(g)
        _, idxs = nn.kneighbors(query[i:i + 1])

        retrieved_labels = g_labels[idxs[0]]

        if query_labels[i] in retrieved_labels:
            correct += 1

    return correct / n_query


def piece_retrieval_table(
    space: EmbeddingSpace,
    ns: Tuple[int, ...] = (5, 10),
    verbose: bool = False,
    log_every: int = 100,
) -> Dict[int, Dict[str, float]]:
    table = {}

    for n in ns:
        if verbose:
            print(f"[piece_retrieval_table] Starting Top-{n}", flush=True)

        row = {}

        for query_m in MODALITIES:
            if verbose:
                print(
                    f"[piece_retrieval_table] Top-{n}, query_modality={query_m}",
                    flush=True,
                )

            row[query_m] = piece_retrieval_topn(
                space,
                query_m,
                list(MODALITIES),
                n,
                verbose=verbose,
                log_every=log_every,
            )

        row["avg"] = float(np.mean(list(row.values())))
        table[n] = row

    return table


# --------------------------------------------------------------------- #
# Neighbor modality composition
# --------------------------------------------------------------------- #

def neighbor_modality_composition(
    space: EmbeddingSpace,
    k: int = 5,
    exclude_query_modality: bool = False,
    verbose: bool = False,
    log_every: int = 100,
) -> Dict[str, Dict[str, float]]:
    """
    For each query modality, returns the proportion of the k nearest
    neighbors that come from each modality.
    """
    n = len(space.labels)
    result = {}

    for query_m in MODALITIES:
        if verbose:
            print(
                f"[neighbor_modality_composition] query_modality={query_m}, "
                f"k={k}, exclude_query_modality={exclude_query_modality}",
                flush=True,
            )

        gallery_mods = [
            m for m in MODALITIES
            if (m != query_m or not exclude_query_modality)
        ]

        query = space.embeddings[query_m]

        gallery_parts = []
        gallery_mod_tags = []

        for m in gallery_mods:
            gallery_parts.append(space.embeddings[m])
            gallery_mod_tags.extend([m] * n)

        gallery = np.concatenate(gallery_parts, axis=0)
        gallery_mod_tags = np.array(gallery_mod_tags)

        counts = {m: 0 for m in MODALITIES}

        for i in range(n):
            if verbose and (i % log_every == 0 or i == n - 1):
                print(
                    f"[neighbor_modality_composition] query_modality={query_m}, "
                    f"processed {i + 1}/{n}",
                    flush=True,
                )

            mask = np.ones(len(gallery_mod_tags), dtype=bool)

            if not exclude_query_modality and query_m in gallery_mods:
                offset = gallery_mods.index(query_m) * n
                mask[offset + i] = False

            g = gallery[mask]
            g_tags = gallery_mod_tags[mask]

            kk = min(k, len(g))

            nn = NearestNeighbors(n_neighbors=kk, metric="euclidean").fit(g)
            _, idxs = nn.kneighbors(query[i:i + 1])

            for tag in g_tags[idxs[0]]:
                counts[tag] += 1

        total = sum(counts.values())
        result[query_m] = {
            m: (counts[m] / total if total else 0.0)
            for m in MODALITIES
        }

    return result


# --------------------------------------------------------------------- #
# Baseline vs projected gain
# --------------------------------------------------------------------- #

def improvement_over_baseline(
    baseline_row: Dict[str, float],
    projected_row: Dict[str, float],
) -> Dict[str, str]:
    out = {}

    for m in list(MODALITIES) + ["avg"]:
        if m in baseline_row and m in projected_row and baseline_row[m] is not None:
            delta = projected_row[m] - baseline_row[m]
            sign = "+" if delta >= 0 else ""
            out[m] = f"{projected_row[m] * 100:.2f} ({sign}{delta * 100:.2f})"

    return out


# --------------------------------------------------------------------- #
# Three-way ablation: raw vs frozen+projected vs finetuned+projected
# --------------------------------------------------------------------- #
#
# Descompone la ganancia observada al finetunear + proyectar en:
#
#     (1) raw                    -> encoders congelados, sin proyección
#     (2) frozen_projected       -> encoders congelados, proyección entrenada
#     (3) finetuned_projected    -> encoders finetuneados, proyección entrenada
#
#     gain_from_projection = (2) - (1)   # aporte solo de la cabeza de proyección
#     gain_from_finetuning = (3) - (2)   # aporte solo de finetunear encoders
#     gain_total            = (3) - (1)   # ganancia total (confundida)
#
# --------------------------------------------------------------------- #

def three_way_classification_ablation(
    raw_space: EmbeddingSpace,
    frozen_projected_space: EmbeddingSpace,
    finetuned_projected_space: EmbeddingSpace,
    k: int,
    average: str = "macro",
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """
    Ejecuta full_classification_table sobre las tres condiciones y devuelve
    las tablas de ganancia descompuestas, una por fila de gallery
    (audio / image / score / combined).
    """
    raw_table = full_classification_table(raw_space, k, average=average)
    frozen_table = full_classification_table(frozen_projected_space, k, average=average)
    finetuned_table = full_classification_table(finetuned_projected_space, k, average=average)

    out = {}
    for gallery_m in raw_table.keys():
        out[gallery_m] = {
            "raw": raw_table[gallery_m],
            "frozen_projected": frozen_table[gallery_m],
            "finetuned_projected": finetuned_table[gallery_m],
            "gain_from_projection": improvement_over_baseline(
                raw_table[gallery_m], frozen_table[gallery_m]
            ),
            "gain_from_finetuning": improvement_over_baseline(
                frozen_table[gallery_m], finetuned_table[gallery_m]
            ),
            "gain_total": improvement_over_baseline(
                raw_table[gallery_m], finetuned_table[gallery_m]
            ),
        }
    return out


def three_way_retrieval_ablation(
    raw_space: EmbeddingSpace,
    frozen_projected_space: EmbeddingSpace,
    finetuned_projected_space: EmbeddingSpace,
    ns: Tuple[int, ...] = (5, 10),
    verbose: bool = False,
) -> Dict[int, Dict[str, Dict[str, float]]]:
    """
    Igual que three_way_classification_ablation pero para Top-N retrieval.
    """
    raw_table = piece_retrieval_table(raw_space, ns=ns, verbose=verbose)
    frozen_table = piece_retrieval_table(frozen_projected_space, ns=ns, verbose=verbose)
    finetuned_table = piece_retrieval_table(finetuned_projected_space, ns=ns, verbose=verbose)

    out = {}
    for n in ns:
        out[n] = {
            "raw": raw_table[n],
            "frozen_projected": frozen_table[n],
            "finetuned_projected": finetuned_table[n],
            "gain_from_projection": improvement_over_baseline(
                raw_table[n], frozen_table[n]
            ),
            "gain_from_finetuning": improvement_over_baseline(
                frozen_table[n], finetuned_table[n]
            ),
            "gain_total": improvement_over_baseline(
                raw_table[n], finetuned_table[n]
            ),
        }
    return out


def three_way_cross_modal_ablation(
    raw_space: EmbeddingSpace,
    frozen_projected_space: EmbeddingSpace,
    finetuned_projected_space: EmbeddingSpace,
    k: int,
    average: str = "macro",
) -> Dict[str, Dict[str, Dict[str, Optional[float]]]]:
    """
    Igual que three_way_classification_ablation pero usando
    cross_modal_exclusion_table (excluye la modalidad de la query del gallery).
    """
    raw_table = cross_modal_exclusion_table(raw_space, k, average=average)
    frozen_table = cross_modal_exclusion_table(frozen_projected_space, k, average=average)
    finetuned_table = cross_modal_exclusion_table(finetuned_projected_space, k, average=average)

    out = {}
    for gallery_m in raw_table.keys():
        out[gallery_m] = {
            "raw": raw_table[gallery_m],
            "frozen_projected": frozen_table[gallery_m],
            "finetuned_projected": finetuned_table[gallery_m],
            "gain_from_projection": improvement_over_baseline(
                raw_table[gallery_m], frozen_table[gallery_m]
            ),
            "gain_from_finetuning": improvement_over_baseline(
                frozen_table[gallery_m], finetuned_table[gallery_m]
            ),
            "gain_total": improvement_over_baseline(
                raw_table[gallery_m], finetuned_table[gallery_m]
            ),
        }
    return out


def print_gain_summary(ablation_row: Dict[str, Dict[str, float]], title: str = "") -> None:
    """
    Imprime en formato legible las tres columnas de ganancia
    (proyección / finetuning / total) para una fila del ablation.
    """
    if title:
        print(f"\n=== {title} ===")

    metrics = list(ablation_row["gain_total"].keys())
    header = (
        f"{'metric':<10}{'raw':>10}{'frozen+proj':>14}{'finetune+proj':>16}"
        f"{'  Δproj':>10}{'  Δfinetune':>14}{'  Δtotal':>10}"
    )
    print(header)

    for m in metrics:
        raw_v = ablation_row["raw"].get(m)
        frozen_v = ablation_row["frozen_projected"].get(m)
        finetuned_v = ablation_row["finetuned_projected"].get(m)
        d_proj = ablation_row["gain_from_projection"].get(m, "-")
        d_fine = ablation_row["gain_from_finetuning"].get(m, "-")
        d_total = ablation_row["gain_total"].get(m, "-")

        raw_s = f"{raw_v * 100:.2f}" if raw_v is not None else "-"
        frozen_s = f"{frozen_v * 100:.2f}" if frozen_v is not None else "-"
        finetuned_s = f"{finetuned_v * 100:.2f}" if finetuned_v is not None else "-"

        print(
            f"{m:<10}{raw_s:>10}{frozen_s:>14}{finetuned_s:>16}"
            f"{d_proj:>10}{d_fine:>14}{d_total:>10}"
        )