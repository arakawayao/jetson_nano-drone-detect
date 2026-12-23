#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
echo "WORKSPACE=$PWD"
test -s ../visible_summary.json
test -s ../visible_5k_fast_0.csv
ln -s ../models models
ln -s ../videos videos
ln -s ../mixed_fp16.engine mixed_fp16.engine
ln -s ../visible_5k.mp4 visible_5k.mp4
ln -s ../two_inputs.mp4 two_inputs.mp4
sha256sum native.cpp mixed_fp16.engine
bash compile_native.sh
python3 -B -u mapped_bench.py
