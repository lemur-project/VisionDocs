"""
checkpoint_utils.py
--------------------
Loads encoders as frozen feature extractors (classification head
discarded), in two modes:

    - load_adapted_backbone: loads an already-adapted encoder (full
      fine-tuning / LoRA / QLoRA) from a PyTorch Lightning checkpoint
      produced by `finetune.py`. Used to build T' (adapted embeddings).

    - load_frozen_backbone: loads the already-trained linear-probe /
      frozen-baseline checkpoint (encoder frozen, saved as
      "{encoder}-{label_type}-{dataset}-lp-best.ckpt" under weights/).
      Used to build T (frozen baseline embeddings), needed for the
      three-way ablation in evaluation.py (raw / frozen+projected /
      finetuned+projected).

"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Literal

import torch

from utils.models_finetuning import ImageClassifier, AudioClassifier, TextClassifier
from utils.encoders_registry import ENCODERS


_MODALITY_TO_CLASSIFIER_CLS = {
    "image": ImageClassifier,
    "audio": AudioClassifier,
    "score": TextClassifier,
}

Method = Literal["full", "lora", "qlora"]


@dataclass
class SelectedEncoderConfig:
    """One row of Table 3 / Table 4 in the paper: the adaptation selected
    for a given (dataset, label_type, modality).

    NOTE: this same config (in particular `encoder_name`, `label_type`,
    `dataset`, `balanced`) is also reused to load the FROZEN/linear-probe
    baseline for that modality via load_frozen_backbone(), which resolves
    a different checkpoint filename (see resolve_frozen_ckpt_path). The
    `method` / `lora_*` fields are ignored in that path."""
    dataset: str          # "muscuts" (TriScore) | "mtd"
    label_type: str       # "composer" | "instruments" | "title" | "ensemble"
    encoder_name: str      # key in ENCODERS, e.g. "MERT"
    method: Method = "full"
    lora_r: int = 4
    lora_alpha: int = 8
    lora_dropout: float = 0.1
    balanced: bool = False
    weights_root: str = "weights"
    ckpt_path: str | None = None  # explicit override; if None it's derived

    @property
    def modality(self) -> str:
        return ENCODERS[self.encoder_name]["modality"]

    def resolve_ckpt_path(self) -> str:
        """Rebuilds the checkpoint filename produced by finetune.py's
        `run_tag`, in case you don't want to hardcode explicit paths:

            {encoder}-{label_type}-{ds_name}-{full|lora|qlora}
            -r{r}-a{alpha}-d{drop}-best.ckpt

        stored under `weights[_balanced]/{encoder_name}/`.
        """
        if self.ckpt_path is not None:
            return self.ckpt_path

        root = f"{self.weights_root}_balanced" if self.balanced else self.weights_root
        run_tag = (
            f"{self.encoder_name}-{self.label_type}-{self.dataset}"
            f"-{self.method}-r{self.lora_r}-a{self.lora_alpha}-d{self.lora_dropout}"
        )
        candidate = os.path.join(root, self.encoder_name, f"{run_tag}-best.ckpt")
        if os.path.exists(candidate):
            return candidate

        # Fallback: fuzzy-match any checkpoint for this encoder/label/dataset/method,
        # in case r/alpha/dropout formatting differs slightly (e.g. "8" vs "8.0").
        enc_dir = os.path.join(root, self.encoder_name)
        if os.path.isdir(enc_dir):
            pattern = re.compile(
                rf"^{re.escape(self.encoder_name)}-{re.escape(self.label_type)}-"
                rf"{re.escape(self.dataset)}-{re.escape(self.method)}-.*-best\.ckpt$"
            )
            matches = sorted(f for f in os.listdir(enc_dir) if pattern.match(f))
            if len(matches) == 1:
                return os.path.join(enc_dir, matches[0])
            if len(matches) > 1:
                raise ValueError(f"Ambiguous checkpoint for {self}: {matches}. Keep only the intended file or set ckpt_path.")

        raise FileNotFoundError(
            f"Could not locate checkpoint for {self}. Tried: {candidate}"
        )

    def resolve_frozen_ckpt_path(self) -> str:
        """
        Locates the linear-probe / frozen-baseline checkpoint:

            {encoder}-{label_type}-{ds_name}-lp-best.ckpt

        stored under `weights[_balanced]/{encoder_name}/`, same as
        resolve_ckpt_path() but WITHOUT the -r{r}-a{alpha}-d{drop} suffix
        (a linear probe has no LoRA hyperparameters) and with "lp" instead
        of "full"/"lora"/"qlora" as the method tag.
        """
        root = f"{self.weights_root}_balanced" if self.balanced else self.weights_root
        run_tag = f"{self.encoder_name}-{self.label_type}-{self.dataset}-lp"
        candidate = os.path.join(root, self.encoder_name, f"{run_tag}-best.ckpt")
        if os.path.exists(candidate):
            return candidate

        # Fallback: fuzzy-match in case of minor naming differences.
        enc_dir = os.path.join(root, self.encoder_name)
        if os.path.isdir(enc_dir):
            pattern = re.compile(
                rf"^{re.escape(self.encoder_name)}-{re.escape(self.label_type)}-"
                rf"{re.escape(self.dataset)}-lp-.*best\.ckpt$"
            )
            matches = sorted(f for f in os.listdir(enc_dir) if pattern.match(f))
            if len(matches) == 1:
                return os.path.join(enc_dir, matches[0])
            if len(matches) > 1:
                raise ValueError(f"Ambiguous checkpoint for {self}: {matches}. Keep only the intended file or set ckpt_path.")

        raise FileNotFoundError(
            f"Could not locate frozen/linear-probe checkpoint for {self}. "
            f"Tried: {candidate}"
        )


def load_adapted_backbone(cfg: SelectedEncoderConfig, device: str = "cuda"):
    """
    Loads the Lightning module from checkpoint (reconstructing the exact
    LoRA/QLoRA/full architecture via saved hyperparameters), freezes all
    parameters, and returns it in eval mode.

    The returned object still exposes `.backbone`, `.processor` /
    `.tokenizer`, `.encoder_name`, etc., exactly as defined in finetune.py,
    so preprocessing helpers can be reused as-is.

    -> Produces T' (adapted-encoder embeddings).
    """
    ckpt_path = cfg.resolve_ckpt_path()
    classifier_cls = _MODALITY_TO_CLASSIFIER_CLS[cfg.modality]

    print(f"[checkpoint_utils] Loading ADAPTED {cfg.encoder_name} ({cfg.method}) "
          f"from {ckpt_path}")

    model = classifier_cls.load_from_checkpoint(
        ckpt_path,
        encoder_name=cfg.encoder_name,
        map_location=device,
        strict=False,  # classifier head shape may differ across tasks; we discard it anyway
    )
    model.eval()
    model.to(device)
    for p in model.parameters():
        p.requires_grad_(False)

    return model


def load_frozen_backbone(cfg: SelectedEncoderConfig, device: str = "cuda"):
    """
    Loads the already-trained linear-probe / frozen-baseline checkpoint
    (encoder frozen, only the discarded classification head was trained)
    from `weights[_balanced]/{encoder_name}/{encoder}-{label_type}-{dataset}
    -lp-best.ckpt`, via SelectedEncoderConfig.resolve_frozen_ckpt_path().

    Mirrors load_adapted_backbone exactly, just pointed at the "lp"
    checkpoint instead of the full/lora/qlora one. `cfg.method` /
    `cfg.lora_*` are irrelevant here — only `cfg.encoder_name`,
    `cfg.label_type`, `cfg.dataset`, `cfg.balanced` (and `cfg.weights_root`)
    are used to resolve the path.

    -> Produces T (frozen baseline embeddings).
    """
    ckpt_path = cfg.resolve_frozen_ckpt_path()
    classifier_cls = _MODALITY_TO_CLASSIFIER_CLS[cfg.modality]

    print(f"[checkpoint_utils] Loading FROZEN/linear-probe {cfg.encoder_name} "
          f"from {ckpt_path}")

    model = classifier_cls.load_from_checkpoint(
        ckpt_path,
        encoder_name=cfg.encoder_name,
        map_location=device,
        strict=False,
    )
    model.eval()
    model.to(device)
    for p in model.parameters():
        p.requires_grad_(False)

    return model


def get_hidden_size(encoder_name: str) -> int:
    return ENCODERS[encoder_name]["hidden_size"]