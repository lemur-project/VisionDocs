"""
train_projection.py
---------------------
Trains the shared MLP projection head on top of the (adapted-encoder)
embeddings T', following TriScore's selected configuration:
    - L2-normalized, zero-padded frozen embeddings (already done at
      extraction time, see embeddings_extractor.py)
    - MLP-512 projection head
    - class-balanced weighted cross-entropy (beta=0.9)
    - batch modality balancing
    - Adam, lr=1e-3, up to 50 epochs, early stopping on validation metric

Also supports building the frozen-encoder baselines needed for the
three-way ablation in evaluation.py (raw / frozen+projected /
finetuned+projected): train_projection() is agnostic to whether the
Triplets you pass in come from frozen or finetuned encoders, so the same
function is reused for both conditions via train_projection_and_build_space().
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, accuracy_score

from embeddings_extractor import Triplets
from projection_model import MultimodalProjectionModel
from sampling import ModalityTaggedDataset, ModalityBalancedBatchSampler, class_balanced_weights
from evaluation import EmbeddingSpace


@dataclass
class ProjectionTrainConfig:
    proj_dim: int = 512
    hidden_dim: int | None = None
    dropout: float = 0.1
    lr: float = 1e-3
    batch_size: int = 96          # multiple of 3 recommended
    max_epochs: int = 50
    patience: int = 10
    beta: float = 0.9             # class-balanced loss beta
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 42
    validation_metric: str = "accuracy"  # WACVW 2027; use macro_f1 for the inherited protocol


@torch.no_grad()
def _evaluate_validation(model: MultimodalProjectionModel, val_triplets: Triplets,
                         device: str, metric: str) -> float:
    """Validation score across the three modality-specific classifier outputs."""
    model.eval()
    preds_all, labels_all = [], []
    for modality in ("audio", "image", "score"):
        z = torch.from_numpy(getattr(val_triplets, modality)).float().to(device)
        logits = model(z)
        preds_all.append(logits.argmax(dim=1).cpu().numpy())
        labels_all.append(val_triplets.labels)
    preds = np.concatenate(preds_all)
    labels = np.concatenate(labels_all)
    if metric == "accuracy":
        return float(accuracy_score(labels, preds))
    if metric == "macro_f1":
        return float(f1_score(labels, preds, average="macro", zero_division=0))
    raise ValueError(f"Unknown validation metric: {metric}")


def train_projection(
    train_triplets: Triplets,
    val_triplets: Triplets,
    num_classes: int,
    cfg: ProjectionTrainConfig = ProjectionTrainConfig(),
) -> MultimodalProjectionModel:
    """
    Trains the MLP projection head on top of whatever encoder embeddings
    are inside train_triplets / val_triplets. This function itself does
    NOT care whether those embeddings came from frozen or finetuned
    encoders — that's decided upstream, by which Triplets you pass in.
    """
    torch.manual_seed(cfg.seed)

    input_dim = train_triplets.audio.shape[1]
    model = MultimodalProjectionModel(
        input_dim=input_dim, num_classes=num_classes,
        proj_dim=cfg.proj_dim, hidden_dim=cfg.hidden_dim, dropout=cfg.dropout,
    ).to(cfg.device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    # Class-balanced weighted CE (Section 5.2.2)
    class_weights = class_balanced_weights(
        train_triplets.labels, num_classes, beta=cfg.beta
    ).to(cfg.device)

    dataset = ModalityTaggedDataset(train_triplets)
    sampler = ModalityBalancedBatchSampler(
        dataset, batch_size=cfg.batch_size, shuffle=True, seed=cfg.seed
    )
    loader = DataLoader(dataset, batch_sampler=sampler)

    best_metric = -1.0
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(cfg.max_epochs):
        sampler.set_epoch(epoch)
        model.train()
        running_loss = 0.0
        n_batches = 0

        for z, y, modality in loader:
            z = z.to(cfg.device)
            y = y.to(cfg.device)

            logits = model(z)
            loss = F.cross_entropy(logits, y, weight=class_weights)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            n_batches += 1

        val_metric = _evaluate_validation(model, val_triplets, cfg.device, cfg.validation_metric)
        avg_loss = running_loss / max(1, n_batches)
        print(f"[epoch {epoch:02d}] train_loss={avg_loss:.4f}  val_{cfg.validation_metric}={val_metric:.4f}")

        if val_metric > best_metric:
            best_metric = val_metric
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= cfg.patience:
                print(f"Early stopping at epoch {epoch} (best val_{cfg.validation_metric}={best_metric:.4f})")
                break

    model.load_state_dict(best_state)
    model.eval()
    return model


@torch.no_grad()
def compute_shared_embeddings(model: MultimodalProjectionModel, triplets: Triplets,
                               device: str) -> dict:
    """Returns {modality: h_i array [N, proj_dim]} — the final multimodal
    embedding space H_t (Eq. 7), used downstream for kNN / retrieval."""
    model.eval()
    out = {}
    for modality in ("audio", "image", "score"):
        z = torch.from_numpy(getattr(triplets, modality)).float().to(device)
        h = model.project(z).cpu().numpy()
        out[modality] = h
    return out


# --------------------------------------------------------------------- #
# Three-way ablation support: raw / frozen+projected / finetuned+projected
# --------------------------------------------------------------------- #
#
# raw_space:                T straight from the extractor, no projection.
# frozen_projected_space:   T -> train_projection() -> compute_shared_embeddings()
# finetuned_projected_space: T' -> train_projection() -> compute_shared_embeddings()
#                            (this last one is your original workflow, unchanged)
#
# The projection head is trained fresh each time, on whichever Triplets
# you pass in — that's what makes frozen_projected_space directly
# comparable to finetuned_projected_space in evaluation.py's
# three_way_*_ablation functions.
# --------------------------------------------------------------------- #

def _triplets_ids(triplets: Triplets) -> list[str]:
    """Returns triplets.ids if present, else positional string ids."""
    ids = getattr(triplets, "ids", None)
    if ids is not None:
        return list(ids)
    return [str(i) for i in range(len(triplets.labels))]


def build_raw_space(test_triplets: Triplets) -> EmbeddingSpace:
    """
    raw_space: the frozen-encoder embeddings straight out of the
    extractor, with no projection head applied at all.
    """
    return EmbeddingSpace(
        embeddings={
            "audio": test_triplets.audio,
            "image": test_triplets.image,
            "score": test_triplets.score,
        },
        labels=test_triplets.labels,
        ids=_triplets_ids(test_triplets),
    )


def train_projection_and_build_space(
    train_triplets: Triplets,
    val_triplets: Triplets,
    test_triplets: Triplets,
    num_classes: int,
    cfg: ProjectionTrainConfig = ProjectionTrainConfig(),
) -> EmbeddingSpace:
    """
    Trains a projection head on (train_triplets, val_triplets) and returns
    an EmbeddingSpace built from test_triplets.

    Call this twice to get the two projected conditions of the ablation:
        frozen_projected_space    = train_projection_and_build_space(*frozen_splits, ...)
        finetuned_projected_space = train_projection_and_build_space(*adapted_splits, ...)
    """
    model = train_projection(train_triplets, val_triplets, num_classes=num_classes, cfg=cfg)
    embeddings = compute_shared_embeddings(model, test_triplets, cfg.device)

    return EmbeddingSpace(
        embeddings=embeddings,
        labels=test_triplets.labels,
        ids=_triplets_ids(test_triplets),
    )


def build_three_way_spaces(
    frozen_train_triplets: Triplets,
    frozen_val_triplets: Triplets,
    frozen_test_triplets: Triplets,
    adapted_train_triplets: Triplets,
    adapted_val_triplets: Triplets,
    adapted_test_triplets: Triplets,
    num_classes: int,
    cfg: ProjectionTrainConfig = ProjectionTrainConfig(),
) -> dict[str, EmbeddingSpace]:
    """
    Convenience wrapper: builds all three EmbeddingSpace objects needed by
    evaluation.three_way_classification_ablation / three_way_retrieval_ablation /
    three_way_cross_modal_ablation.

    IMPORTANT: frozen_test_triplets and adapted_test_triplets must contain
    the same underlying examples, in the same order, so the three spaces
    are index-aligned and directly comparable.
    """
    raw_space = build_raw_space(frozen_test_triplets)

    print("[train_projection] Training projection head on FROZEN encoders (T)...")
    frozen_projected_space = train_projection_and_build_space(
        frozen_train_triplets, frozen_val_triplets, frozen_test_triplets,
        num_classes=num_classes, cfg=cfg,
    )

    print("[train_projection] Training projection head on FINETUNED encoders (T')...")
    finetuned_projected_space = train_projection_and_build_space(
        adapted_train_triplets, adapted_val_triplets, adapted_test_triplets,
        num_classes=num_classes, cfg=cfg,
    )

    return {
        "raw": raw_space,
        "frozen_projected": frozen_projected_space,
        "finetuned_projected": finetuned_projected_space,
    }