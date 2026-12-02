"""Overlay aligned Hanzi/pinyin and mux an exact frame-range A/B preview."""

import argparse
from itertools import groupby
import json
import os
from pathlib import Path
import subprocess
from xml.sax.saxutils import escape


def ass_time(frame, fps):
    # ASS cues have centisecond precision. Round down so the first included
    # video timestamp is correct even when an absolute frame is 1/30 s.
    centis = frame * 100 // fps
    seconds, tail = divmod(centis, 100)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02}:{seconds:02}.{tail:02}"


def cue(first, past, fps, style, caption):
    return f"Dialogue: 0,{ass_time(first, fps)},{ass_time(past, fps)},{style},,0,0,0,,{caption}\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("render-dir", "audio", "ffmpeg", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    labels = parser.add_mutually_exclusive_group(required=True)
    labels.add_argument("--alignment", type=Path)
    labels.add_argument("--events", type=Path)
    parser.add_argument("--left-label", default="旧版 · 中文音频口型")
    parser.add_argument("--right-label", default="新版 · 歌词强制对齐")
    parser.add_argument("--panel-label", action="append")
    args = parser.parse_args()
    with (args.render_dir / "render.json").open(encoding="utf-8") as file:
        render = json.load(file)
    with (args.events or args.alignment).open(encoding="utf-8-sig") as file:
        timing = json.load(file)
    first, last = render["first"], render["last"]
    fps = int(timing["fps"])
    count = last - first + 1
    width, height = render["resolution"]
    canvas_height = height + 108
    center = width // 2
    panel_count = render.get("panel_count",2)
    headers = args.panel_label or [args.left_label,args.right_label]
    if len(headers) != panel_count:
        raise ValueError("One label is required per rendered panel")
    text = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {canvas_height}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding
Style: Header,Microsoft YaHei,23,&H00F2F0EA,&H00000000,&H00191C25,&H00191C25,1,0,0,0,100,100,0,0,1,0,0,8,0,0,0,1
Style: Caption,Microsoft YaHei,29,&H00F2F0EA,&H00000000,&H00191C25,&H00191C25,1,0,0,0,100,100,0,0,1,0,0,8,0,0,0,1
Style: Index,Microsoft YaHei,15,&H00D6CCC3,&H00000000,&H00191C25,&H00191C25,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1

[Events]
Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text
"""
    for i, label in enumerate(headers):
        x = width*(2*i+1)//(2*panel_count)
        if any(c in label for c in "{}\\\n"):
            raise ValueError("Unexpected ASS control character in comparison label")
        text += cue(0, count + 1, fps, "Header", rf"{{\pos({x},9)}}{label}")
    text += cue(0, count + 1, fps, "Index", rf"{{\pos(20,{height+68})}}原曲帧 {first}–{last}  ·  {fps} fps")
    if args.events:
        tokens = [dict(row, low_confidence=True) for row in timing["qa"]["unresolved"]]
        tokens.extend(dict(row, low_confidence=False) for row in timing["events"]
                      if row["kind"] == "viseme" and not row.get("disabled") and row.get("pinyin"))
    else:
        tokens = timing["tokens"]
    captions = [""] * count
    for row in sorted(tokens, key=lambda word: not word["low_confidence"]):
        if row["start_sec"] is None:
            continue
        start = max(first, round(row["start_sec"] * fps))
        stop = min(last + 1, max(round(row["end_sec"] * fps), start + 1))
        if stop <= start:
            continue
        label = f'{row["text"]}   {row["pinyin"]}'
        if row["low_confidence"] or row.get("timing") == "estimated":
            label += "  ·  对齐待核"
        if any(c in label for c in "{}\\\n"):
            raise ValueError("Unexpected ASS control character in the lyric token")
        captions[start - first:stop - first] = [label] * (stop - start)
    start = 0
    for caption, frames in groupby(captions):
        stop = start + sum(1 for _ in frames)
        if caption:
            text += cue(start, stop, fps, "Caption",
                        rf"{{\pos({center},{height+58})}}{caption}")
        start = stop
    ass = args.render_dir / "comparison.ass"
    if ass.exists():
        if ass.read_text(encoding="utf-8-sig") != text:
            raise ValueError("The render directory already contains different subtitles")
    else:
        with ass.open("x", encoding="utf-8-sig") as file:
            file.write(text)
    env = os.environ.copy()
    if os.name == "nt":
        cache = args.render_dir.resolve() / "font-cache"
        fonts = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "Fonts"
        fontconfig = args.render_dir / "fonts.conf"
        fontconfig.write_text(
            '<?xml version="1.0"?>\n<fontconfig>'
            f"<dir>{escape(fonts.as_posix())}</dir>"
            f"<cachedir>{escape(cache.as_posix())}</cachedir></fontconfig>\n",
            encoding="utf-8",
        )
        env["FONTCONFIG_FILE"] = str(fontconfig.resolve())
        env["FONTCONFIG_PATH"] = str(args.render_dir.resolve())
    # The output panel is part of the image, and the audio uses the original
    # mix at the same source frame zero as the VMD.
    source = args.audio.resolve(strict=True)
    output = args.output.resolve()
    separators = [f"drawbox=x={i*width//panel_count-1}:y=44:w=2:h={height}:color=0x191c25:t=fill"
                  for i in range(1,panel_count)]
    filter_spec = ",".join(["pad=iw:ih+108:0:44:color=0x191c25",*separators,"ass=comparison.ass"])
    subprocess.run([
        str(args.ffmpeg.resolve(strict=True)), "-hide_banner", "-loglevel", "error", "-n",
        "-framerate", str(fps), "-start_number", "0", "-i", "cmp_%04d.png",
        "-ss", f"{first/fps:.9f}", "-i", str(source), "-map", "0:v", "-map", "1:a:0",
        "-vf", filter_spec, "-t", f"{count/fps:.9f}", "-c:v", "libx264", "-crf", "18",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
        "-map_metadata", "-1", "-map_chapters", "-1", "-write_tmcd", "0",
        str(output),
    ], check=True, cwd=args.render_dir, env=env)


if __name__ == "__main__":
    main()
