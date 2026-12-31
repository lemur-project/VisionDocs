"""
sampling.py
------------
- ModalityBalancedBatchSampler: ensures each mini-batch contains
  (roughly) equal numbers of samples from each modality, as described in
  TriScore Section 5.2 ("we apply a batch modality balancing technique").
- class_balanced_weights: effective-number-of-samples re-weighting
  (Cui et al. 2019), used for the class-weighted cross-entropy loss
  selected in TriScore Section 5.2.2 (beta = 0.9).
"""
from __future__ import annotations

import math
from typing import List

import numpy as np
import torch
from torch.utils.data import Sampler, Dataset


class ModalityTaggedDataset(Dataset):
    """Wraps the triplet matrices from `embeddings_extractor.Triplets` into
    a flat per-(sample, modality) dataset, as in Eq. 3 of the paper:
    T' = {(z_i^m, y_i, m)}.
    """

    MODALITIES = ("audio", "image", "score")

    def __init__(self, triplets):
        self.triplets = triplets
        self.n = len(triplets.ids)

    def __len__(self):
        return self.n * len(self.MODALITIES)

    def __getitem__(self, flat_idx):
        modality_idx, sample_idx = divmod(flat_idx, self.n)
        modality = self.MODALITIES[modality_idx]
        z = getattr(self.triplets, modality)[sample_idx]
        y = self.triplets.labels[sample_idx]
        return torch.from_numpy(z).float(), int(y), modality

    def modality_of(self, flat_idx) -> str:
        modality_idx, _ = divmod(flat_idx, self.n)
        return self.MODALITIES[modality_idx]


class ModalityBalancedBatchSampler(Sampler[List[int]]):
    """Yields batches with an equal number of samples per modality.

    `batch_size` should ideally be a multiple of 3 (number of modalities);
    if not, the remainder is distributed round-robin.
    """

    def __init__(self, dataset: ModalityTaggedDataset, batch_size: int,
                 shuffle: bool = True, seed: int = 42, drop_last: bool = True):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.drop_last = drop_last
        self.epoch = 0

        n = dataset.n
        self.indices_by_modality = {
            "audio": list(range(0 * n, 1 * n)),
            "image": list(range(1 * n, 2 * n)),
            "score": list(range(2 * n, 3 * n)),
        }

        per_modality = batch_size // 3
        remainder = batch_size - per_modality * 3
        self._per_modality_counts = {"audio": per_modality, "image": per_modality,
                                      "score": per_modality}
        modalities = ("audio", "image", "score")
        for i in range(remainder):
            self._per_modality_counts[modalities[i]] += 1

        min_len = min(len(v) for v in self.indices_by_modality.values())
        self.num_batches = min_len // per_modality if per_modality > 0 else 0

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        shuffled = {}
        for m, idxs in self.indices_by_modality.items():
            idxs = list(idxs)
            if self.shuffle:
                rng.shuffle(idxs)
            shuffled[m] = idxs

        cursors = {m: 0 for m in shuffled}
        for _ in range(self.num_batches):
            batch = []
            for m, count in self._per_modality_counts.items():
                start = cursors[m]
                end = start + count
                batch.extend(shuffled[m][start:end])
                cursors[m] = end
            if self.shuffle:
                rng.shuffle(batch)
            yield batch

    def __len__(self):
        return self.num_batches


def class_balanced_weights(labels: np.ndarray, num_classes: int,
                            beta: float = 0.9) -> torch.Tensor:
    """Effective number of samples re-weighting (Cui et al., CVPR 2019),
    used in TriScore as the default imbalance-mitigation strategy."""
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    counts = np.clip(counts, 1, None)  # avoid div-by-zero for unseen classes
    effective_num = 1.0 - np.power(beta, counts)
    weights = (1.0 - beta) / effective_num
    weights = weights / weights.sum() * num_classes
    return torch.tensor(weights, dtype=torch.float32)
