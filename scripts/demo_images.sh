#!/usr/bin/env bash
# Copies a few MVTec AD test images into a flat folder for showing the demo: per category two
# good parts and the first image of every defect type, named {category}_{type}_{id}.png.
# Test images only: the memory banks never saw them and tau was not fitted on them.
# MVTec AD is CC BY-NC-SA 4.0, so the folder stays out of git (.gitignore); rerun to rebuild.
#
# Usage: scripts/demo_images.sh [out-dir]   (default: demo_images/; data from $ARGUS_DATA_DIR or data/)
set -euo pipefail
cd "$(dirname "$0")/.."
data="${ARGUS_DATA_DIR:-data}/mvtec_ad"
out="${1:-demo_images}"
[ -d "$data" ] || { echo "no MVTec AD under $data (see make data-mvtec)" >&2; exit 1; }
mkdir -p "$out"
n=0
for test in "$data"/*/test; do
  category=$(basename "$(dirname "$test")")
  for dir in "$test"/*/; do
    type=$(basename "$dir")
    left=1; [ "$type" = good ] && left=2
    for path in "$dir"*.png; do  # globs expand sorted
      [ "$left" -gt 0 ] || break
      cp "$path" "$out/${category}_${type}_$(basename "$path")"
      left=$((left - 1)); n=$((n + 1))
    done
  done
done
cat > "$out/ATTRIBUTION.txt" <<TXT
Images from the MVTec Anomaly Detection dataset (MVTec AD), test split, unchanged.
Bergmann et al., "MVTec AD - A Comprehensive Real-World Dataset for Unsupervised Anomaly
Detection", CVPR 2019. https://www.mvtec.com/company/research/datasets/mvtec-ad
Licence: CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/). Non-commercial use only.
TXT
echo "$n images in $out/"
