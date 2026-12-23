#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
mkdir -p models videos logs results
if [[ ! -x nx_native ]]; then bash compile_native.sh; fi
for name in mixed ir rgb; do
    if [[ ! -s "models/$name.engine" ]]; then
        test -s "models/$name.onnx"
        bash build_cached.sh "$name"
    fi
done
echo "Ready"
