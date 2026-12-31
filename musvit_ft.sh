#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
if [[ $# -ne 2 ]]; then
  echo "Usage: $0 <triscore|mtd> <composer|instruments|title|ensemble>" >&2
  exit 1
fi
DATASET="$1"
LABEL="$2"
case "$DATASET/$LABEL" in
  triscore/composer|triscore/instruments|triscore/title|mtd/composer|mtd/instruments|mtd/ensemble) ;;
  *) echo "Unsupported dataset/target: $DATASET/$LABEL" >&2; exit 1 ;;
esac

if ! compgen -G "weights/MusViT/MusViT-${LABEL}-${DATASET}-full-*-best.ckpt" > /dev/null; then
  python finetune.py --dataset "$DATASET" --encoder MusViT --label_type "$LABEL" --experiment_id 1 --max_epochs 50 --no_wandb
fi
python run_pipeline.py --dataset "$DATASET" --label_type "$LABEL" --variant musvit_finetuned --cache_dir "cache/${DATASET}_${LABEL}_musvit_finetuned" --device "${DEVICE:-cuda}"
