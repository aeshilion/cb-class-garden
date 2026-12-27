#!/bin/bash
# Pictures to films: tools/films.sh PICTURES (folders year, walk, thuja, bulbs, iris, bloom, depth, divide; the hedge film needs year/0307.png)
# The planting film comes as PICTURES/plant.mp4, made with AI after the Blender pictures; this writes the note into it.
in=$1; cd "$(dirname "$0")/.." || exit 1
x264="-c:v libx264 -preset slow -pix_fmt yuv420p -movflags +faststart"
silence="-f lavfi -i anullsrc=r=48000:cl=stereo"
seekable="-g 6 -keyint_min 6 -sc_threshold 0 -bf 0"  # dragging jumps to any picture
[ -f "$in/year/0000.png" ] && ffmpeg -nostdin -v error -y -framerate 24 -i "$in/year/%04d.png" -vf hqdn3d=1:1:2:2 $x264 -crf 26 $seekable shared/year.mp4
[ -d "$in/walk" ] && ffmpeg -nostdin -v error -y -framerate 24 -i "$in/walk/%04d.png" -vf hqdn3d=1:1:2:2 $x264 -crf 24 $seekable shared/walk.mp4
# the iris chapter: only complete sets of pictures, each with its poster
poster() { ffmpeg -nostdin -v error -y -i "$in/$1.png" -vf scale=1280:720:flags=lanczos -q:v 3 -update 1 "assets/$2.jpg"; }
for set in iris:0407:0000 bloom:0143:0143 depth:0095:0000; do
  IFS=: read -r name last still <<< "$set"
  if [ -f "$in/$name/$last.png" ]; then poster "$name/$still" "$name" && ffmpeg -nostdin -v error -y -framerate 24 -i "$in/$name/%04d.png" -vf "scale=1920:1080:flags=lanczos,hqdn3d=1:1:2:2" $x264 -crf 23 $seekable "shared/$name.mp4"
  elif [ -d "$in/$name" ]; then echo "$name skipped: no picture $last.png"; fi
done
hd="scale=1920:1080:flags=lanczos,format=yuv420p"
work() { ffmpeg -nostdin -v error -y -framerate 24 -i "$in/$1/%04d.png" $silence -vf "$hd" $x264 -crf 22 -g 24 -c:a aac -b:a 32k -shortest "$2"; }
[ -f "$in/plant.mp4" ] && ffmpeg -nostdin -v error -y -i "$in/plant.mp4" -i tools/film/made-with-ai.png $silence -filter_complex "[0:v][1:v]overlay=format=auto,format=yuv420p[v]" \
  -map "[v]" -map 2:a $x264 -crf 19 -g 24 -c:a aac -b:a 32k -shortest modules/05-autumn/instructions/plant.mp4
[ -d "$in/bulbs" ] && work bulbs modules/05-autumn/instructions/bulbs.mp4
last=$(node -p "String(Math.round(require('./data/films.json').divide.seconds * 24) - 1).padStart(4, 0)")
if [ -f "$in/divide/$last.png" ]; then poster divide/0108 divide && work divide modules/07-iris/instructions/divide.mp4
elif [ -d "$in/divide" ]; then echo "divide skipped: no picture $last.png. Does \"seconds\" in data/films.json fit?"; fi
# the hedge film ends in the bare border and then in the same border in July
[ -d "$in/thuja" ] && ffmpeg -nostdin -v error -y -framerate 24 -i "$in/thuja/%04d.png" -framerate 24 -loop 1 -t 3.5 -i "$in/thuja/0756.png" -framerate 24 -loop 1 -t 4.5 -i "$in/year/0307.png" $silence -filter_complex \
  "[0:v]trim=end_frame=745,setpts=PTS-STARTPTS,$hd,setsar=1[a];[1:v]$hd,setsar=1[b];[2:v]$hd,setsar=1[c];[a][b]xfade=duration=1:offset=30.04[d];[d][c]xfade=duration=1:offset=32.54,format=yuv420p[v]" \
  -map "[v]" -map 3:a $x264 -crf 22 -g 24 -c:a aac -b:a 32k -shortest modules/02-room/instructions/thuja.mp4
ls -la shared/*.mp4 modules/*/instructions/*.mp4
