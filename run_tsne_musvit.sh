#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

CACHE_ROOT="${CACHE_ROOT:-${SCRIPT_DIR}/cache}"
FIGURES_DIR="${FIGURES_DIR:-${SCRIPT_DIR}/tsne_figures}"
TSNE_SCRIPT="${SCRIPT_DIR}/tsne_analysis_musvit.py"

if [[ ! -f "${TSNE_SCRIPT}" ]]; then
  echo "Error: no se encuentra ${TSNE_SCRIPT}" >&2
  exit 1
fi

mkdir -p "${FIGURES_DIR}"

echo "TriScore - Composer: MusViT fine-tuneado + proyectado (espacio final)"
"${PYTHON_BIN}" "${TSNE_SCRIPT}" \
  --dataset triscore --label composer \
  --cache_root "${CACHE_ROOT}" \
  --conditions PROJ_FT \
  --n_classes 6 \
  --samples_per_class 8 \
  --title "" \
  --output "${FIGURES_DIR}/tsne_triscore_composer_musvit_final.pdf"

echo "Completado. Figura guardada en: ${FIGURES_DIR}/tsne_triscore_composer_musvit_final.pdf"