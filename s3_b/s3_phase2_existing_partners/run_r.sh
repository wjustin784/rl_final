#!/bin/bash
set -eu
source s3_phase2_existing_partners/env.sh
for stage in pilot expansion; do
  out=$p/data/raw/r_$stage
  if [ ! -f "$out/episodes.csv" ]; then
    opt=()
    if [ -e "$out/provenance.json" ]; then opt+=(--resume); fi
    "$py" -m experiments.s3.research.run --config "$p/manifests/r_$stage.json" --out "$out" --workers 4 "${opt[@]}"
  fi
  "$py" "$p/scripts/verify_r.py" "$stage"
done
