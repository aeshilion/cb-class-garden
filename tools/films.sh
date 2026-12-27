#!/bin/bash
# Pictures to films: tools/films.sh PICTURES (folders year, walk, thuja, bulbs, plant, planted; the hedge film needs year/0307.png)
in=$1; cd "$(dirname "$0")/.." || exit 1
x264="-c:v libx264 -preset slow -pix_fmt yuv420p -movflags +faststart"
silence="-f lavfi -i anullsrc=r=48000:cl=stereo"
seekable="-g 6 -keyint_min 6 -sc_threshold 0 -bf 0"  # dragging jumps to any picture
[ -f "$in/year/0000.png" ] && ffmpeg -nostdin -v error -y -framerate 24 -i "$in/year/%04d.png" -vf hqdn3d=1:1:2:2 $x264 -crf 26 $seekable shared/year.mp4
[ -d "$in/walk" ] && ffmpeg -nostdin -v error -y -framerate 24 -i "$in/walk/%04d.png" -vf hqdn3d=1:1:2:2 $x264 -crf 24 $seekable shared/walk.mp4
hd="scale=1920:1080:flags=lanczos,format=yuv420p"
work() { ffmpeg -nostdin -v error -y -framerate 24 -i "$in/$1/%04d.png" $silence -vf "$hd" $x264 -crf 22 -g 24 -c:a aac -b:a 32k -shortest "$2"; }
# the gardener fades out, and the same border comes back some weeks later
[ -d "$in/planted" ] && ffmpeg -nostdin -v error -y -framerate 24 -i "$in/plant/%04d.png" -framerate 24 -start_number 696 -i "$in/planted/%04d.png" $silence -filter_complex \
  "[0:v]$hd,setsar=1[a];[1:v]$hd,setsar=1[b];[a][b]xfade=duration=0.5:offset=29,format=yuv420p[v]" -map "[v]" -map 2:a $x264 -crf 22 -g 24 -c:a aac -b:a 32k -shortest modules/05-autumn/instructions/plant.mp4
[ -d "$in/bulbs" ] && work bulbs modules/05-autumn/instructions/bulbs.mp4
# the hedge film ends in the bare border and then in the same border in July
[ -d "$in/thuja" ] && ffmpeg -nostdin -v error -y -framerate 24 -i "$in/thuja/%04d.png" -framerate 24 -loop 1 -t 3.5 -i "$in/thuja/0756.png" -framerate 24 -loop 1 -t 4.5 -i "$in/year/0307.png" $silence -filter_complex \
  "[0:v]trim=end_frame=745,setpts=PTS-STARTPTS,$hd,setsar=1[a];[1:v]$hd,setsar=1[b];[2:v]$hd,setsar=1[c];[a][b]xfade=duration=1:offset=30.04[d];[d][c]xfade=duration=1:offset=32.54,format=yuv420p[v]" \
  -map "[v]" -map 3:a $x264 -crf 22 -g 24 -c:a aac -b:a 32k -shortest modules/02-room/instructions/thuja.mp4
ls -la shared/*.mp4 modules/*/instructions/*.mp4
