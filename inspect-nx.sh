#!/usr/bin/env bash
set -eu
cd /home/zxn/nx_multimodal_03
tr -d '\000' < /proc/device-tree/model
echo
head -1 /etc/nv_tegra_release
df -h .
pkg-config --modversion opencv4 gstreamer-app-1.0 gstreamer-video-1.0 || true
sha256sum native.cpp tracking.hpp
find . -maxdepth 3 -type f \( -name '*.engine' -o -name '*.onnx' -o -name 'nx_*' \) -printf '%p %s bytes\n'
find . -maxdepth 4 -type f -name '*.mp4' ! -path './results/*' -print0 |
while IFS= read -r -d '' video; do
    printf '%s ' "$video"
    ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,width,height,avg_frame_rate,nb_frames -of csv=p=0 "$video" || true
done
for item in nvv4l2decoder nvv4l2h264enc; do
    gst-inspect-1.0 "$item" | grep -E 'maxperf|enable-max-performance|preset-level|num-extra-surfaces' || true
done
printf 'Static images (JPEG/PNG): '
find . -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \) -printf . | wc -c
find . -maxdepth 5 -type f -name 'run.log' -exec grep -H -E '^RESULT .*frames=5000 ' {} + | head -10 || true
