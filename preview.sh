#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
folder="${1:?pass a dual result folder}"
test -s "$folder/summary.json"
ffmpeg -nostdin -n -v error -i "$folder/infrared.mp4" -i "$folder/visible.mp4" \
  -filter_complex "[0:v]scale=640:512,setsar=1,drawtext=text='IR':fontsize=22:fontcolor=white:x=12:y=12:box=1:boxcolor=black@0.6[ir];[1:v]scale=896:504,pad=896:512:0:4,setsar=1,drawtext=text='RGB':fontsize=22:fontcolor=white:x=12:y=12:box=1:boxcolor=black@0.6[rgb];[ir][rgb]hstack=inputs=2[v]" \
  -map '[v]' -an -c:v libx264 -preset veryfast -threads 3 -crf 20 -pix_fmt yuv420p -movflags +faststart "$folder/preview.mp4"
ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=width,height,avg_frame_rate,duration,nb_read_frames -of csv=p=0 "$folder/preview.mp4"
sha256sum "$folder/preview.mp4"
