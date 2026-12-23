#!/usr/bin/env bash
set -euo pipefail
umask 077
echo "NX live build: $PWD" >&2
engine=../mixed_fp16.engine
printf '%s  %s\n' 74ac5040a3b38917a9b5cdac7679b059fb34304a7fc371e911409cf897562e2a "$engine" | sha256sum -c - >&2
python3 -B -m unittest discover -s live -p test_fusion.py
g++ -O3 -pthread -std=c++17 -mcpu=native -shared -fPIC -DNX_STREAM_NVDEC live/local_video.cpp \
  -I/usr/local/cuda/include -L/usr/local/cuda/lib64 -lcudart -lnvinfer \
  $(pkg-config --cflags --libs opencv4 gstreamer-app-1.0 gstreamer-video-1.0) -o live/engine.so
exec python3 -B -u live/node.py "$engine" ../videos/20190926_134054_1_1
