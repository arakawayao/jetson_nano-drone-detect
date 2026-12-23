#!/bin/bash
set -eu
cd "$(dirname "$0")"
umask 077
if [ -e nx_tracking ]; then echo "nx_tracking already exists"; exit 1; fi
g++ -O3 -std=c++17 -mcpu=native nx_run.cpp -I/usr/local/cuda/include -L/usr/local/cuda/lib64 -lcudart -lnvinfer $(pkg-config --cflags --libs opencv4 gstreamer-app-1.0) -o nx_tracking
