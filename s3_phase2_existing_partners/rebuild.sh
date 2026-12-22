#!/bin/bash
# Rebuild estimates and charts using only the saved event tables and metadata.
set -eu
source s3_phase2_existing_partners/env.sh
for name in analyze supplement figures tables; do
    "$py" "$p/scripts/$name.py"
done
