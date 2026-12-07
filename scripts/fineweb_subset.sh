#!/usr/bin/env bash
# Copy the first N Arrow files of a save_to_disk FineWeb dir to DST with a trimmed state.json, so a short profiling
# job loads its data in seconds instead of indexing all 12,990 files (~20 min on helios storage).
# Usage: fineweb_subset.sh SRC DST [N]   (N defaults to 2, ~1 GB, ~240M tokens)
set -euo pipefail
src=$1
dst=$2
n=${3:-2}
mkdir -p "$dst"
cp "$src/dataset_info.json" "$dst/"
python3 - "$src" "$dst" "$n" <<'EOF'
import json
import shutil
import sys

src, dst, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
state = json.load(open(f"{src}/state.json"))
state["_data_files"] = state["_data_files"][:n]
for entry in state["_data_files"]:
    shutil.copy(f"{src}/{entry['filename']}", f"{dst}/{entry['filename']}")
json.dump(state, open(f"{dst}/state.json", "w"))
EOF
echo "fineweb_subset: $n files from $src in $dst, $(du -sh "$dst" | cut -f1), ${SECONDS}s"
