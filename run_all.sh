#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
for target in composer instruments title; do
  bash musvit_frozen.sh triscore "$target"
  bash musvit_ft.sh triscore "$target"
done
for target in composer instruments ensemble; do
  bash musvit_frozen.sh mtd "$target"
  bash musvit_ft.sh mtd "$target"
done
