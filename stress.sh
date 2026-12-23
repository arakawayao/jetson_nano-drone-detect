#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
seq=20190926_134054_1_1
mkdir -p videos/replay_5x
for key in infrared visible; do
    src="videos/$seq/${key}_h264.mp4"
    target="videos/replay_5x/${key}_h264.mp4"
    if [[ ! -s "$target" ]]; then
        ffmpeg -v error -i "$src" -an -c:v copy -bsf:v h264_mp4toannexb,h264_metadata=tick_rate=200/1 -f h264 - | ffmpeg -v error -n -fflags +genpts -framerate 100 -r 100 -f h264 -i - -an -c:v copy -video_track_timescale 10000 -movflags +faststart "$target"
    fi
    ffprobe -v error -show_entries stream=width,height,avg_frame_rate,duration,nb_frames -of csv=p=0 "$target"
    python3 -B run.py --mode "$key" --sequence replay_5x --single
done
python3 -B run.py --sequence replay_5x --single
echo REPLAY_DONE
