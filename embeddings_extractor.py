"""
embeddings_extractor.py
------------------------
Builds the modality-wise embedding dataset for a given (dataset,
label_type, partition), using EITHER:

    - encoder_mode="adapted" (default): ADAPTED encoders (full FT / LoRA /
      QLoRA) loaded from Lightning checkpoints via
      checkpoint_utils.load_adapted_backbone -> produces T' (Eq. 3 in the
      paper / Eq. 2 in TriScore).

    - encoder_mode="frozen": off-the-shelf pretrained encoders, no
      checkpoint applied, via checkpoint_utils.load_frozen_backbone ->
      produces T, the frozen baseline needed for the three-way ablation
      in evaluation.py (raw / frozen+projected / finetuned+projected).

Design choice
-------------
The provided `MUSCUTSDataset` / `MTDataset` classes are single-modality:
you instantiate one dataset per modality with the SAME (label_type,
partition), and they load metadata from the SAME partition file — so rows
are aligned. However, to avoid relying on positional-order guarantees
(e.g. `glob.glob` ordering in MTDataset.load_metadata is not guaranteed
stable across independent instantiations), we align triplets explicitly by
an excerpt-level ID:

    - MUSCUTS (TriScore) -> row["file_path"]   (unique per excerpt)
    - MTD               -> row["MTDID"]        (unique per theme/excerpt)

For each modality we build a dict {id: (raw_embedding, label)}, then take
the intersection of IDs across the three modalities to form the final
triplet set. Any ID missing in some modality is dropped (should not happen
in a well-formed aligned dataset, but we warn if it does).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Tuple, List, Literal, Callable, Union

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from checkpoint_utils import (
    SelectedEncoderConfig,
    load_adapted_backbone,
    load_frozen_backbone,
)

# --------------------------------------------------------------------- #
# >>> ADJUST THESE IMPORTS to your actual project layout <<<
# --------------------------------------------------------------------- #
from data_utils.muscuts_dataset import MUSCUTSDataset
from data_utils.mtd_dataset import MTDataset
from data_utils.data_preprocessing import resample_audio

ID_COLUMN = {
    "muscuts": "file_path",
    "mtd": "MTDID",
}

DATASET_CLS = {
    "muscuts": MUSCUTSDataset,
    "mtd": MTDataset,
}

EncoderMode = Literal["adapted", "frozen"]
EncoderModeSpec = Union[EncoderMode, Dict[str, EncoderMode]]

def _resolve_mode(encoder_mode: "EncoderModeSpec", modality: str) -> "EncoderMode":
    """Allows encoder_mode to be either a single mode for all modalities,
    or a per-modality dict, e.g. {"audio": "adapted", "image": "frozen",
    "score": "adapted"}."""
    if isinstance(encoder_mode, dict):
        return encoder_mode[modality]
    return encoder_mode

_BACKBONE_LOADER: Dict[EncoderMode, Callable] = {
    "adapted": load_adapted_backbone,
    "frozen": load_frozen_backbone,
}


@dataclass
class Triplets:
    """Container for an embedding set (T or T') for a single
    (dataset, label_type, partition)."""
    audio: np.ndarray          # [N, d_common]
    image: np.ndarray          # [N, d_common]
    score: np.ndarray          # [N, d_common]
    labels: np.ndarray         # [N]
    ids: List[str]             # excerpt ids, aligned across modalities
    label_names: Dict[int, str]


def _build_single_modality_dataset(ds_name: str, label_type: str, partition: str,
                                    modality: str, encoder_name: str = None):
    ds_cls = DATASET_CLS[ds_name]
    kwargs = dict(
        root_dir=_DATASET_ROOTS[ds_name],
        input_modality=modality,
        partition=partition,
        balanced_dataset=False,
        encoder_name=encoder_name,
    )

    if ds_name == "mtd":
        kwargs["label_type"] = label_type
    else:  # muscuts
        kwargs["label_type"] = label_type
    return ds_cls(**kwargs)


# Fill these in (or pass root dirs through `extract_triplets(..., root_dir=...)`)
_DATASET_ROOTS = {
    "muscuts": os.environ.get("TRISCORE_ROOT", "data/MUSCUTS"),
    "mtd": os.environ.get("MTD_ROOT", "data/MTD_KERN"),
}

# --------------------------------------------------------------------- #
# Per-modality forward passes (mirrors finetune.py's classifier forward,
# minus the discarded classification head).
# --------------------------------------------------------------------- #

def _autocast_context(device: str):
    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    dtype = torch.bfloat16 if use_cuda and torch.cuda.is_bf16_supported() else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype, enabled=use_cuda)

@torch.no_grad()
def _embed_image_batch(model, pil_images, device):
    processed = model.processor(
        images=pil_images,
        return_tensors="pt"
    )

    backbone_inputs = {
        "pixel_values": processed["pixel_values"].to(device)
    }

    # Only present for MuSViT + MTD
    if "patch_mask" in processed:
        backbone_inputs["patch_mask"] = processed["patch_mask"].to(device)

    with _autocast_context(device):
        features = model.backbone(backbone_inputs)

    if features.dim() == 4:
        features = F.adaptive_avg_pool2d(
            features, (1, 1)
        ).flatten(1)

    return features.float().cpu().numpy()

@torch.no_grad()
def _embed_audio_batch(model, waveform_sr_pairs, device):
    inputs = model._preprocess_audio(waveform_sr_pairs)
    inputs = {k: v.to(device=device) for k, v in inputs.items()}

    with _autocast_context(device):
        features = model.backbone(inputs)

    return features.float().cpu().numpy()


@torch.no_grad()
def _embed_text_batch(model, kern_strings, device):
    tokenized = model.tokenizer(
        list(kern_strings),
        padding=True,
        truncation=True,
        return_tensors="pt",
    ).to(device)

    with _autocast_context(device):
        features = model.backbone({
            "input_ids": tokenized["input_ids"],
            "attention_mask": tokenized["attention_mask"],
        })

    return features.float().cpu().numpy()


_EMBED_FN = {
    "image": _embed_image_batch,
    "audio": _embed_audio_batch,
    "score": _embed_text_batch,
}

def _configure_model_for_dataset(
    model,
    ds_name: str,
    modality: str,
    encoder_name: str
):
    """
    Configure dataset-specific preprocessing.

    Currently only MuSViT requires special handling:
    - MUSCUTS/TriScore: original resize to 1024x1024
    - MTD: preserve aspect ratio + white padding + patch mask
    """

    if modality != "image":
        return

    if encoder_name != "MusViT":
        return

    mtd_mode = str(ds_name).lower() == "mtd"

    # Set mode in MuSViT backbone
    model.backbone.mtd_mode = mtd_mode

    # Rebuild processor so it uses the same mode
    model.processor = model.backbone.get_processor()

    print(
        f"🎼 MuSViT preprocessing: "
        f"{'MTD padding + masked pooling' if mtd_mode else 'original TriScore mode'}"
    )

def _extract_modality_dict(
    ds_name: str,
    label_type: str,
    partition: str,
    modality: str,
    cfg: SelectedEncoderConfig,
    device: str,
    batch_size: int,
    encoder_mode: EncoderMode,
) -> Tuple[Dict[str, np.ndarray], Dict[str, int], Dict[int, str]]:
    """Returns (id -> embedding), (id -> label_idx), (label_idx -> label_name)."""
    dataset = _build_single_modality_dataset(ds_name, label_type, partition, modality, encoder_name=cfg.encoder_name)

    backbone_loader = _BACKBONE_LOADER[encoder_mode]
    model = backbone_loader(cfg, device=device)

    _configure_model_for_dataset(
        model=model,
        ds_name=ds_name,
        modality=modality,
        encoder_name=cfg.encoder_name,
    )

    model.eval()

    id_col = ID_COLUMN[ds_name]
    embed_fn = _EMBED_FN[modality]

    id_to_emb: Dict[str, np.ndarray] = {}
    id_to_label: Dict[str, int] = {}

    n = len(dataset)
    for start in tqdm(range(0, n, batch_size),
                       desc=f"[{ds_name}/{label_type}/{partition}] {modality} "
                            f"({cfg.encoder_name}, {encoder_mode})"):
        end = min(start + batch_size, n)
        rows = dataset.metadata.iloc[start:end]
        raw_batch = []
        labels_batch = []
        ids_batch = []
        for local_idx, (_, row) in zip(range(start, end), rows.iterrows()):
            x, y = dataset[local_idx]
            raw_batch.append(x)
            labels_batch.append(y)
            ids_batch.append(str(row[id_col]))

        embs = embed_fn(model, raw_batch, device)
        for _id, emb, y in zip(ids_batch, embs, labels_batch):
            id_to_emb[_id] = emb
            id_to_label[_id] = y

    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    return id_to_emb, id_to_label, dataset.i2l


def extract_triplets(
    ds_name: str,
    label_type: str,
    partition: str,
    encoder_cfgs: Dict[str, SelectedEncoderConfig],  # {"audio": cfg, "image": cfg, "score": cfg}
    device: str = "cuda",
    batch_size: int = 4,
    l2_normalize: bool = True,
    encoder_mode: EncoderModeSpec = "adapted",
) -> Triplets:
    """
    Extracts and aligns embeddings for all three modalities for a given
    (dataset, label_type, partition).

    encoder_mode:
        "adapted" (default) -> uses the LoRA/full-FT/QLoRA checkpoint for
            each modality's encoder (checkpoint_utils.load_adapted_backbone).
            Produces T'.
        "frozen" -> uses the off-the-shelf pretrained encoder, no
            checkpoint applied (checkpoint_utils.load_frozen_backbone).
            Produces T, the baseline needed for the three-way ablation.

    In both modes `encoder_cfgs` is the SAME dict (e.g. from
    selected_configs.get_selected_configs) — in "frozen" mode only
    `cfg.encoder_name` is actually used per config; the adaptation-related
    fields (method/lora_*/ckpt_path) are ignored.
    """
    per_modality: Dict[str, Dict[str, np.ndarray]] = {}
    per_modality_labels: Dict[str, Dict[str, int]] = {}
    label_names = None

    for modality in ("audio", "image", "score"):
        cfg = encoder_cfgs[modality]
        mode = _resolve_mode(encoder_mode, modality)
        id_to_emb, id_to_label, i2l = _extract_modality_dict(
            ds_name, label_type, partition, modality, cfg, device, batch_size,
            encoder_mode=mode,
        )
        per_modality[modality] = id_to_emb
        per_modality_labels[modality] = id_to_label
        label_names = i2l  # identical across modalities (same label_type)

    # --- align by ID intersection ---
    ids_a = set(per_modality["audio"].keys())
    ids_i = set(per_modality["image"].keys())
    ids_s = set(per_modality["score"].keys())
    common_ids = sorted(ids_a & ids_i & ids_s)

    missing = (ids_a | ids_i | ids_s) - set(common_ids)
    if missing:
        print(f"⚠️  {len(missing)} ids present in only some modalities were "
              f"dropped (dataset={ds_name}, label_type={label_type}, "
              f"partition={partition}, encoder_mode={encoder_mode}). This "
              f"should not happen for a well-formed aligned dataset — "
              f"check ID columns.")

    # sanity check: labels must agree across modalities for the same id
    if not common_ids:
        raise ValueError("No aligned excerpts found across modalities.")
    for _id in common_ids:
        ya = per_modality_labels["audio"][_id]
        yi = per_modality_labels["image"][_id]
        ys = per_modality_labels["score"][_id]
        assert ya == yi == ys, f"Label mismatch across modalities for id={_id}"

    d_common = max(
        per_modality["audio"][common_ids[0]].shape[0],
        per_modality["image"][common_ids[0]].shape[0],
        per_modality["score"][common_ids[0]].shape[0],
    )

    def _to_matrix(modality: str) -> np.ndarray:
        mat = np.stack([per_modality[modality][_id] for _id in common_ids])
        if l2_normalize:
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            mat = mat / norms
        if mat.shape[1] < d_common:
            pad = d_common - mat.shape[1]
            mat = np.pad(mat, ((0, 0), (0, pad)), mode="constant")
        return mat.astype(np.float32)

    audio_mat = _to_matrix("audio")
    image_mat = _to_matrix("image")
    score_mat = _to_matrix("score")
    labels = np.array([per_modality_labels["audio"][_id] for _id in common_ids])

    return Triplets(
        audio=audio_mat, image=image_mat, score=score_mat,
        labels=labels, ids=common_ids, label_names=label_names,
    )


def extract_adapted_triplets(
    ds_name: str,
    label_type: str,
    partition: str,
    encoder_cfgs: Dict[str, SelectedEncoderConfig],
    device: str = "cuda",
    batch_size: int = 4,
    l2_normalize: bool = True,
) -> Triplets:
    """Thin wrapper: extract_triplets(..., encoder_mode='adapted') -> T'."""
    return extract_triplets(
        ds_name, label_type, partition, encoder_cfgs,
        device=device, batch_size=batch_size, l2_normalize=l2_normalize,
        encoder_mode="adapted",
    )


def extract_frozen_triplets(
    ds_name: str,
    label_type: str,
    partition: str,
    encoder_cfgs: Dict[str, SelectedEncoderConfig],
    device: str = "cuda",
    batch_size: int = 4,
    l2_normalize: bool = True,
) -> Triplets:
    """Thin wrapper: extract_triplets(..., encoder_mode='frozen') -> T
    (the baseline needed for evaluation.three_way_*_ablation)."""
    return extract_triplets(
        ds_name, label_type, partition, encoder_cfgs,
        device=device, batch_size=batch_size, l2_normalize=l2_normalize,
        encoder_mode="frozen",
    )


def save_triplets(triplets: Triplets, out_path: str):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez_compressed(
        out_path,
        audio=triplets.audio, image=triplets.image, score=triplets.score,
        labels=triplets.labels, ids=np.asarray(triplets.ids, dtype=str),
        label_names=np.asarray([str(triplets.label_names[i]) for i in sorted(triplets.label_names)], dtype=str),
    )
    print(f"✅ Saved triplets to {out_path} "
          f"({len(triplets.ids)} excerpts, dim={triplets.audio.shape[1]})")


def load_triplets(path: str) -> Triplets:
    data = np.load(path, allow_pickle=False)
    return Triplets(
        audio=data["audio"], image=data["image"], score=data["score"],
        labels=data["labels"], ids=list(data["ids"]),
        label_names={i: str(name) for i, name in enumerate(data["label_names"])} if "label_names" in data else {},
    )