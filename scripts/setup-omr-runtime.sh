#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

if ! command -v uv >/dev/null 2>&1; then
    echo "Error: 'uv' is required to provision the standalone Python 3.12 OMR runtime." >&2
    echo "Install uv from https://docs.astral.sh/uv/ and re-run this script." >&2
    exit 1
fi

rm -rf omr-runtime
uv venv --python 3.12 --relocatable --seed omr-runtime

# Materialize standalone Python binary & stdlib so the bundle has zero external symlinks
py_real="$(python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' omr-runtime/bin/python3.12)"
py_root="$(cd "$(dirname "$py_real")/.." && pwd -P)"

rm -rf omr-runtime
mkdir -p omr-runtime/bin omr-runtime/lib
cp "$py_root/bin/python3.12" omr-runtime/bin/python3.12
chmod 755 omr-runtime/bin/python3.12
ln -s python3.12 omr-runtime/bin/python3
ln -s python3.12 omr-runtime/bin/python
if [ -f "$py_root/lib/libpython3.12.dylib" ]; then
    cp "$py_root/lib/libpython3.12.dylib" omr-runtime/lib/libpython3.12.dylib
    install_name_tool -id "@rpath/libpython3.12.dylib" omr-runtime/lib/libpython3.12.dylib
    codesign --force --sign - omr-runtime/lib/libpython3.12.dylib
fi
cp -R "$py_root/lib/python3.12" omr-runtime/lib/python3.12

uv pip install --python omr-runtime/bin/python \
    "homr==0.7.1" \
    "rapidocr==3.10.0" \
    "onnxruntime==1.32.0" \
    "opencv-python-headless==4.14.0.94" \
    "pyguitarpro==0.11"

# Pre-download SegNet and TrOMR ONNX weights for offline execution
omr-runtime/bin/python - <<'PY'
from homr.segmentation.inference import download_weights as dl_seg
from homr.transformer.inference import download_weights as dl_tr
dl_seg(use_gpu=True)
dl_tr(use_gpu=False)
PY

# Strip local host prefixes from sysconfig metadata and clear bytecode caches
omr-runtime/bin/python - "$py_root" <<'PY'
import sys
from pathlib import Path

prefix = sys.argv[1]
for sysconfig in Path("omr-runtime/lib/python3.12").glob("_sysconfigdata*.py"):
    text = sysconfig.read_text(encoding="utf-8")
    sysconfig.write_text(text.replace(prefix, "/install"), encoding="utf-8")
PY

find omr-runtime \( -name "__pycache__" -o -name "*.pyc" -o -name "*.coreml_cache" -o -name ".DS_Store" \) -exec rm -rf {} +
echo "OMR runtime ready in omr-runtime/"
