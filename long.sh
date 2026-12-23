#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
echo "WORKSPACE=$PWD"
test -s ../benchmark.json
test -s ../mixed_fp16.engine
ln -s ../mixed_fp16.engine mixed_fp16.engine
ln -s ../../models models
ln -s ../../videos videos
bash compile_native.sh
python3 -B -u long_bench.py ..
