set -euo pipefail
cd "$(dirname "$0")"
umask 077
cd "videos/$1"
for key in infrared visible; do
  ffmpeg -nostdin -v error -n -i "$key.mp4" -an -c:v libx264 -threads 3 -preset veryfast -crf 15 -pix_fmt yuv420p -bf 0 "${key}_h264.mp4"
  ffprobe -v error -select_streams v:0 -count_frames -show_entries stream=width,height,avg_frame_rate,duration,nb_read_frames -of csv=p=0 "${key}_h264.mp4"
done
echo PAIRED_VIDEO_READY
