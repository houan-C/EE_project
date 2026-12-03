#!/usr/bin/env bash
set -euo pipefail

# Generate 300-frame 320x180 H.265 (CRF=34, GOP=2) test clip and 1280x720 reference clip
# from QFD/test_footage.MP4 into STVSR/clips/

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
SRC_VIDEO="${1:-$REPO_ROOT/QFD/test_footage.MP4}"
OUT_DIR="$SCRIPT_DIR/clips"
FRAMES="${2:-300}"

mkdir -p "$OUT_DIR"

ffmpeg -y -i "$SRC_VIDEO" -frames:v "$FRAMES" \
  -vf "scale=320:180:flags=bicubic" -pix_fmt yuv420p \
  -c:v libx265 -preset ultrafast -tune zerolatency -crf 34 -g 2 \
  -x265-params "keyint=2:min-keyint=2:scenecut=0:bframes=0" \
  "$OUT_DIR/test_320x180_crf34_gop2_${FRAMES}f.mp4"

ffmpeg -y -i "$SRC_VIDEO" -frames:v "$FRAMES" \
  -vf "scale=1280:720:flags=bicubic" -pix_fmt yuv420p \
  -c:v libx264 -crf 12 -preset fast \
  "$OUT_DIR/ref_1280x720_${FRAMES}f.mp4"
