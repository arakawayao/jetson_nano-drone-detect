#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
echo "WORKSPACE=$PWD"
bash check-login.sh
test -x ../nx_native
test -s ../models/mixed.onnx
test -s ../models/mixed.engine
test ! -e nx_native
test ! -e mixed_fp16.engine
sha256sum ../nx_native ../models/mixed.onnx ../models/mixed.engine native.cpp tracking.hpp
ln -s ../videos videos
ln -s ../models models
echo BUILD_TRACKING
g++ -O3 -std=c++17 -mcpu=native test_tracking.cpp $(pkg-config --cflags --libs opencv4) -o test_tracking
./test_tracking
echo BUILD_NATIVE
bash compile_native.sh
echo BUILD_FP16
/usr/src/tensorrt/bin/trtexec --onnx=../models/mixed.onnx --fp16 --noTF32 --workspace=1024 --buildOnly --saveEngine=mixed_fp16.engine 2>&1 | tee engine.log
test -s mixed_fp16.engine
sha256sum mixed_fp16.engine
python3 -B -u bench.py
