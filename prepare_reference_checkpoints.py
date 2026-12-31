"""List or train the target-specific reference encoders without cloning another repo."""
from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

from selected_configs import SELECTED


def training_command(cfg):
    cmd = [sys.executable, "finetune.py", "--dataset", cfg.dataset,
           "--label_type", cfg.label_type, "--encoder", cfg.encoder_name,
           "--experiment_id", "1", "--lora_r", str(cfg.lora_r),
           "--lora_alpha", str(cfg.lora_alpha), "--lora_dropout", str(cfg.lora_dropout),
           "--no_wandb"]
    if cfg.method == "lora":
        cmd.append("--use_lora")
    elif cfg.method == "qlora":
        cmd.append("--use_qlora")
    if cfg.balanced:
        cmd.append("--balanced_dataset")
    return cmd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=list(SELECTED))
    parser.add_argument("--label_type")
    parser.add_argument("--include_visual_reference", action="store_true",
                        help="Include the PaliGemma reference checkpoint, not just audio and score.")
    parser.add_argument("--train", action="store_true", help="Train missing checkpoints; default only prints commands.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    import os
    os.chdir(root)
    selected = [(ds, label, modalities) for ds, targets in SELECTED.items()
                for label, modalities in targets.items()
                if (args.dataset is None or ds == args.dataset)
                and (args.label_type is None or label == args.label_type)]
    if not selected:
        parser.error("No matching dataset/target configuration.")
    for ds, label, modalities in selected:
        for modality, cfg in modalities.items():
            if modality == "image" and not args.include_visual_reference:
                continue
            try:
                path = cfg.resolve_ckpt_path()
                print(f"[exists] {ds}/{label}/{modality}: {path}", flush=True)
                continue
            except FileNotFoundError:
                pass
            cmd = training_command(cfg)
            print(f"[missing] {ds}/{label}/{modality}: {shlex.join(cmd)}", flush=True)
            if args.train:
                subprocess.run(cmd, check=True, cwd=root)
                print(f"[created] {cfg.resolve_ckpt_path()}", flush=True)


if __name__ == "__main__":
    main()
