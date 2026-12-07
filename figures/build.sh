#!/usr/bin/env bash
# Build the report's diagrams as PNG (needs tectonic and pdftoppm).
#   figures/build.sh [out_dir]     default out_dir: ../final/figures next to this repo; DPI=400
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
out="${1:-$here/../../final/figures}"
dpi="${DPI:-400}"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
for name in architecture learning mdp mlp mlp_net overview; do
  "${TECTONIC:-tectonic}" --outdir "$tmp" "$here/$name.tex" >/dev/null 2>&1
  pdftoppm -r "$dpi" -png -singlefile "$tmp/$name.pdf" "$out/$name"
  echo "wrote $out/$name.png"
done
