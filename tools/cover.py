"""Cover: one border, a quarter of it in each season. python3 tools/cover.py YEAR_PICTURES OUT.jpg"""
import sys
from PIL import Image, ImageDraw
year, out = sys.argv[1:3]
W, H = 1920, 1080
edges = [0, 560, 960, 1385, W]
frames = [28, 180, 372, 440]  # January, April, August, October
cover = Image.new('RGB', (W, H))
for a, b, f in zip(edges, edges[1:], frames):
    cover.paste(Image.open(f'{year}/{f:04d}.png').convert('RGB').crop((a, 0, b, H)), (a, 0))
line = ImageDraw.Draw(cover)
for x in edges[1:-1]:
    line.rectangle((x - 3, 0, x + 2, H), fill='white')
cover.resize((1280, 720), Image.LANCZOS).save(out, quality=88)
