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

CKPT="weights/MusViT/MusViT-${LABEL}-${DATASET}-lp-best.ckpt"
if [[ ! -f "$CKPT" ]]; then
  bash musvit_lp.sh "$DATASET" "$LABEL"
fi
python run_pipeline.py --dataset "$DATASET" --label_type "$LABEL" --variant musvit_frozen --cache_dir "cache/${DATASET}_${LABEL}_musvit_frozen" --device "${DEVICE:-cuda}"
