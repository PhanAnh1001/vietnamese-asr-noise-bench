#!/bin/sh
# Download VIVOS from Zenodo, verify the published MD5, then extract.
# VIVOS is CC BY-NC-SA 4.0: it is downloaded at run time and never stored in this repo.
# Usage: sh scripts/fetch_vivos.sh <data-dir>
set -eu
VIVOS_URL="https://zenodo.org/api/records/7068130/files/vivos.tar.gz/content"
VIVOS_MD5="72972a8b14050f3f11ea7c3debabd7af"  # published on the Zenodo record
DEST="${1:?usage: fetch_vivos.sh <data-dir>}"
mkdir -p "$DEST"
ARCHIVE="$DEST/vivos.tar.gz"
if [ ! -f "$ARCHIVE" ]; then
  curl -fL --retry 3 -o "$ARCHIVE.part" "$VIVOS_URL"
  mv "$ARCHIVE.part" "$ARCHIVE"
fi
if command -v md5sum >/dev/null 2>&1; then GOT=$(md5sum "$ARCHIVE" | cut -d' ' -f1); else GOT=$(md5 -q "$ARCHIVE"); fi
[ "$GOT" = "$VIVOS_MD5" ] || { echo "MD5 mismatch: got $GOT, expected $VIVOS_MD5" >&2; exit 3; }
[ -d "$DEST/vivos" ] || tar xzf "$ARCHIVE" -C "$DEST"
echo "VIVOS ready at $DEST/vivos"
