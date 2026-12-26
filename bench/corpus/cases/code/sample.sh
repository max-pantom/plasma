#!/usr/bin/env bash
set -euo pipefail
dir="${1:-.}"
shopt -s nullglob
for f in "$dir"/*.log; do
  n=$(grep -c "ERROR" "$f" || true)
  printf '%-40s %5d errors\n' "$(basename "$f")" "$n"
done | sort -k2 -n -r | head -n 10
find "$dir" -type f -mtime +30 -name '*.tmp' -print0 | xargs -0 -r rm -v
