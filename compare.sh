#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
for i in {1..180}; do
    if [[ -s models/rgb.engine && -s models/mixed.engine && -x nx_native ]]; then break; fi
    sleep 5
done
test -x nx_native
for args in "mixed dual" "specialists dual" "baseline dual" "mixed visible" "mixed infrared" "specialists visible" "mixed dual" "mixed dual"; do
    read -r model mode <<< "$args"
    python3 -B run.py --model "$model" --mode "$mode" --single
done
echo COMPLETE
