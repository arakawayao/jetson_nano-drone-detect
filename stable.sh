#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
# stdout is reserved for the result archive. Diagnostics go to the user's console.
{
    echo "WORKSPACE=$PWD"
    test -x ../mapped_zEwXeXVa/nx_native
    test -s ../tiles.csv
    test -s ../two_inputs.mp4
    test -s ../visible_5k.mp4
    test -s ../visible_5k.json
    test -s ../mixed_fp16.engine
    ln -s ../videos videos
    ln -s ../mixed_fp16.engine mixed_fp16.engine
    ln -s ../two_inputs.mp4 two_inputs.mp4
    printf '%s  %s\n' 74ac5040a3b38917a9b5cdac7679b059fb34304a7fc371e911409cf897562e2a mixed_fp16.engine | sha256sum -c -
    sha256sum native.cpp tracking.hpp frame_plan.hpp ../mapped_zEwXeXVa/nx_native
    python3 -B -m unittest test_evaluation
    g++ -O3 -std=c++17 -mcpu=native test_tracking.cpp $(pkg-config --cflags --libs opencv4) -o test_tracking
    ./test_tracking
    bash compile_native.sh
    python3 -B -u stable_bench.py
} 2>&1 | tee board.log >&2
tar -cf - board.log summary.json control_tiles.csv stable_tiles.csv control_visible.csv stable_visible.csv \
    control_720p.csv stable_720p.csv control_infrared.csv stable_infrared.csv \
    stable_tiles.mp4 stable_visible.mp4 stable_infrared.mp4 stable_720p.mp4
