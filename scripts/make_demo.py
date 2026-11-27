"""Render the measured token race as a GIF and two MP4s."""

import argparse
import json
import math
from bisect import bisect_right
from functools import lru_cache
from pathlib import Path
from subprocess import PIPE, Popen

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

FPS = 25
BG = "#0c1019"
CARD = "#141c29"
BORDER = "#293548"
TEXT = "#f4f7ff"
MUTED = "#b0bdd2"
BASELINE = "#b4c7eb"
ACCENT = "#7be9c0"
LOGO = Path(__file__).resolve().parents[1] / "docs/assets/fastloop.png"


@lru_cache
def font(size: int, *, bold: bool = False):
    file = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(file, size)
    except OSError:
        return ImageFont.load_default(size=size)


def wrap(text: str, width: int, face) -> list[str]:
    lines = []
    for paragraph in text.split("\n"):
        line = ""
        for word in paragraph.split():
            candidate = f"{line} {word}" if line else word
            if line and face.getlength(candidate) > width:
                lines.append(line)
                line = word
            else:
                line = candidate
        lines.append(line)
    return lines


class Race:
    def __init__(self, trace: dict):
        self.trace = trace
        self.tokens = trace["tokens_per_run"]
        with Image.open(LOGO) as logo:
            self.logo = logo.resize((52, 52), Image.Resampling.LANCZOS)
        self.runs = {}
        for mode in ("sequential", "fast"):
            events = trace["runs"][mode]["tokens"]
            times = [token["time_s"] for token in events]
            if (
                len(times) != self.tokens
                or not times
                or sorted(times) != times
                or any(not math.isfinite(t) or t < 0 for t in times)
            ):
                raise ValueError(f"Invalid timestamps for {mode}.")
            self.runs[mode] = (events, times)
        self.end = max(times[-1] for _, times in self.runs.values())

    def frame(self, t: float, width: int, height: int) -> Image.Image:
        canvas = Image.new("RGB", (width, height), BG)
        draw = ImageDraw.Draw(canvas)
        margin, gap = 36, 20
        body_size = 23 if width >= 1150 else 22
        face = font(body_size)
        canvas.paste(self.logo, (margin, 28), self.logo)
        draw.text((margin + 67, 30), "FastLoop", fill=TEXT, font=font(41, bold=True))
        draw.text(
            (margin, 92),
            f"{self.trace['model'].split('/')[-1].replace('NVIDIA-Nemotron-Labs-', '').removesuffix('-BF16')}   /   {self.trace['loops']}-loop decoding",
            fill=MUTED,
            font=font(20, bold=True),
        )
        shown_prompt = " ".join(self.trace["prompt"].split())
        prompt_width = width - 2 * margin - 112
        prompt_face = font(17)
        prompt_lines = wrap(shown_prompt, prompt_width, prompt_face)
        if len(prompt_lines) > 2:
            prompt_lines = prompt_lines[:2]
            last_line = wrap(prompt_lines[-1], prompt_width - int(prompt_face.getlength("…")), prompt_face)[0]
            prompt_lines[-1] = last_line + "…"
        draw.text((margin, 139), "Prompt", fill=MUTED, font=font(17, bold=True))
        draw.text((margin, 163), f"{self.trace['prompt_tokens']:,} tokens", fill=MUTED, font=font(16))
        for i, line in enumerate(prompt_lines):
            draw.text((margin + 112, 139 + 24 * i), line, fill=TEXT, font=prompt_face)

        panel_width = (width - 2 * margin - gap) // 2
        top, bottom = 205, height - 73
        for i, (mode, title, color) in enumerate(
            (("sequential", "Sequential", BASELINE), ("fast", "FastLoop", ACCENT))
        ):
            x = margin + i * (panel_width + gap)
            inner = x + 23
            draw.rounded_rectangle((x, top, x + panel_width, bottom), 17, fill=CARD, outline=BORDER, width=2)
            draw.text((inner, top + 16), title, fill=TEXT, font=font(26, bold=True))
            tokens, times = self.runs[mode]
            count = bisect_right(times, t)
            done = count == len(times)
            elapsed = times[-1] if done else t
            speed = (count - 1) / (elapsed - times[0]) if count > 1 and elapsed > times[0] else 0.0
            draw.text((inner, top + 61), f"{speed:4.1f} tok/s", fill=color, font=font(30, bold=True))
            time_label = f"Finished {elapsed:.2f} s" if done else f"{elapsed:.2f} s"
            draw.text(
                (x + panel_width - 23, top + 76),
                time_label,
                anchor="rs",
                fill=TEXT if done else MUTED,
                font=font(17),
            )
            bar_end = x + panel_width - 23
            draw.rounded_rectangle((inner, top + 107, bar_end, top + 112), 2, fill=BORDER)
            if count:
                draw.rounded_rectangle(
                    (inner, top + 107, inner + (bar_end - inner) * count / len(times), top + 112),
                    2,
                    fill=color,
                )

            content = "".join(event["text"] for event in tokens[:count]).lstrip()
            if content:
                y = top + 132
                step = body_size + 11
                max_lines = (bottom - 56 - y) // step + 1
                lines = wrap(content, panel_width - 46, face)
                for offset, line in enumerate(lines[-max_lines:]):
                    draw.text((inner, y + offset * step), line, fill=TEXT, font=face)
            elif not count:
                draw.text((inner, top + 132), "Reading prompt…", fill=MUTED, font=face)
            draw.text(
                (bar_end, bottom - 16),
                f"{count} / {len(times)} tokens",
                anchor="rs",
                fill=MUTED,
                font=font(16),
            )

        hardware = self.trace["hardware"].replace("A100-SXM4-80GB", "A100 80GB")
        dtype = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}.get(
            self.trace["dtype"], self.trace["dtype"]
        )
        sampling = f"T={self.trace['temperature']:g}  /  top-p {self.trace['top_p']:g}"
        draw.text((margin, height - 37), f"{hardware}, {dtype}    ·    {sampling}", fill=MUTED, font=font(17))
        draw.text(
            (width - margin, height - 24), "Recorded in real time", anchor="rs", fill=MUTED, font=font(17)
        )
        return canvas


def render(race: Race, path: Path, size: tuple[int, int], hold: float, *, gif: Path | None = None) -> None:
    width, height = size
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-crf",
        "14",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    palette = race.frame(race.end, width, height).quantize(colors=256) if gif is not None else None
    frames = []
    with Popen(cmd, stdin=PIPE) as encoder:
        with encoder.stdin:
            for i in range(math.ceil((race.end + hold) * FPS)):
                frame = race.frame(i / FPS, width, height)
                encoder.stdin.write(frame.tobytes())
                if palette is not None:
                    frames.append(frame.quantize(palette=palette, dither=Image.Dither.NONE))
        if encoder.wait():
            raise RuntimeError("ffmpeg could not encode the demo.")
    if gif is not None:
        frames[0].save(
            gif, save_all=True, append_images=frames[1:], duration=1000 // FPS, loop=0, optimize=True
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, default=Path("docs/demo/trace.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("docs/demo"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    race = Race(json.loads(args.trace.read_text(encoding="utf-8")))
    render(race, args.output_dir / "race.mp4", (1200, 744), 3.6, gif=args.output_dir / "race.gif")
    render(race, args.output_dir / "race-short.mp4", (1032, 888), 2.0)


if __name__ == "__main__":
    main()
