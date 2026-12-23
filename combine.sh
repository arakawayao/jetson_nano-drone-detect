#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
folder="${1:?pass a dual result folder}"
test -s "$folder/summary.json"
ffmpeg -nostdin -n -v error -i "$folder/infrared.mp4" -i "$folder/visible.mp4" \
  -filter_complex "[0:v]scale=800:640,pad=800:688:0:48:color=0x101d2b,setsar=1,drawtext=text='01   /   INFRARED     +     YOLOv8n':fontsize=22:fontcolor=white:x=12:y=12:fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf[ir];[1:v]scale=1120:630,pad=1120:688:0:53:color=0x101d2b,setsar=1,drawtext=text='02   /   VISIBLE     +     YOLOv8n':fontsize=22:fontcolor=white:x=12:y=12:fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf[rgb];[ir][rgb]hstack=inputs=2[v]" \
  -map '[v]' -an -c:v libx264 -preset veryfast -threads 3 -crf 20 -pix_fmt yuv420p -movflags +faststart "$folder/IR_RGB_NX.mp4"
ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=width,height,avg_frame_rate,duration,nb_read_frames -of csv=p=0 "$folder/IR_RGB_NX.mp4"
sha256sum "$folder/IR_RGB_NX.mp4"
