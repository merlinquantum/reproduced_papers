#!/usr/bin/env bash
# Download every file in acquisition_manifest.tsv anonymously from Hugging Face
# at the pinned revision, then verify size and hash (LFS sha256 or git blob sha1).
# Usage: bash download_manifest.sh <manifest.tsv> <paper data root>
set -euo pipefail
manifest="$1"; root="$2"
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
failures=0
tail -n +2 "$manifest" | while IFS=$'\t' read -r slug kind repo rev path size htype hash; do
  hash="${hash%$'\r'}"  # tolerate a manifest checked out with CRLF line endings
  prefix=""; [ "$kind" = "datasets" ] && prefix="datasets/"
  dest="$root/$slug/$path"; mkdir -p "$(dirname "$dest")"
  url="https://huggingface.co/${prefix}${repo}/resolve/${rev}/${path}"
  if [ ! -f "$dest" ] || [ "$(stat -f%z "$dest" 2>/dev/null || stat -c%s "$dest")" != "$size" ]; then
    curl -sS -L --fail --retry 3 -C - -A "data-acquisition-script" -o "$dest" "$url"
  fi
  got_size=$(stat -f%z "$dest" 2>/dev/null || stat -c%s "$dest")
  if [ "$htype" = "sha256" ]; then got=$(shasum -a 256 "$dest" | cut -d' ' -f1); else got=$(git hash-object "$dest"); fi
  if [ "$got_size" = "$size" ] && [ "$got" = "$hash" ]; then echo "OK   $slug/$path"; else echo "FAIL $slug/$path size=$got_size hash=$got"; fi
done
