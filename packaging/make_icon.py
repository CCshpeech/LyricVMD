"""Generate the studio's rounded waveform icon with Pillow."""
from pathlib import Path
from PIL import Image, ImageDraw

root = Path(__file__).resolve().parents[1] / "app/assets"
root.mkdir(parents=True, exist_ok=True)
size = 768
icon = Image.new("RGBA", (size, size))
tile = Image.new("RGBA", icon.size)
tone = ImageDraw.Draw(tile)
for y in range(size):
    weight = y / (size - 1)
    tone.line((0, y, size, y), fill=(37 + round(weight*13), 38 - round(weight*8), 48))
mask = Image.new("L", icon.size)
ImageDraw.Draw(mask).rounded_rectangle((28, 28, 740, 740), radius=170, fill=255)
icon.paste(tile, (0, 0), mask)
draw = ImageDraw.Draw(icon)
draw.rounded_rectangle((32, 32, 736, 736), radius=165, outline="#65545b", width=7)

# The center bars form a waveform, with a contrasting playback cursor.
for x, h in [(155, 111), (244, 243), (333, 357), (422, 217), (511, 302), (600, 111)]:
    half = h / 2
    draw.rounded_rectangle((x-28, 373-half, x+28, 373+half), radius=28, fill="#ffae88")
draw.rounded_rectangle((181, 596, 586, 616), radius=10, fill="#7bdac4")
draw.ellipse((485, 581, 535, 631), fill="#a0f3dc")
icon = icon.resize((256, 256), Image.Resampling.LANCZOS)
icon.save(root / "lyricvmd.png", optimize=True)
icon.save(root / "lyricvmd.ico", sizes=[(n, n) for n in (16, 32, 48, 64, 128, 256)])
