#!/usr/bin/env bash
set -euo pipefail
umask 077
sha256sum -c media.sha256
tar -xf media.tar
printf '%s  %s\n' 74ac5040a3b38917a9b5cdac7679b059fb34304a7fc371e911409cf897562e2a ../mixed_fp16.engine | sha256sum -c -
tr -d '\000' </proc/device-tree/model
echo
nvpmodel -q || true
python3 -B -m unittest discover -s live -p test_fusion.py
g++ -O3 -pthread -std=c++17 -mcpu=native -shared -fPIC live/local_video.cpp \
  -I/usr/local/cuda/include -L/usr/local/cuda/lib64 -lcudart -lnvinfer \
  $(pkg-config --cflags --libs opencv4 gstreamer-app-1.0) -o live/engine.so
for dir in raw/uav*; do
    clip=${dir##*/}
    echo "Preparing $clip from original frames"
    codec=mjpeg
    if [[ $(od -An -tu1 -N1 "$dir/000001.jpg") -eq 137 ]]; then codec=png; fi
    ffmpeg -nostdin -loglevel error -n -framerate 30 -start_number 1 -c:v "$codec" -i "$dir/%06d.jpg" \
      -vf 'pad=ceil(iw/16)*16:ceil(ih/16)*16:0:0' -c:v libx264 -threads 3 -preset veryfast \
      -crf 15 -pix_fmt yuv420p -bf 0 "$clip.mp4"
    ffprobe -v error -select_streams v:0 -show_entries stream=width,height,avg_frame_rate,nb_frames -of csv=p=0 "$clip.mp4"
done
exec python3 -B -u live/board_run.py
