"""Draw the Vexel application icon: ``uv run python scripts/make_icon.py``.

Writes ``src/vexel/ui/assets/vexel.png`` (1024 px; the window and Dock/taskbar icon),
``vexel.ico`` (Windows installers) and ``vexel.icns`` (macOS app bundles).

The design, in black, white and greys only, with nothing thin so it reads at Dock size:

- a dark rounded square with a slightly lighter disc, a microscope's field of view;
- a "V" whose arms are staircases of large square pixels, darker at the top (the image as pixels);
- at the V's point a white particle inside a thick white ring (an object and its segmentation).

``--preview DIR`` writes it at several sizes there instead.
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parents[1] / "src" / "vexel" / "ui" / "assets"
S = 4  # supersampling
N = 1024 * S


def _grey(v: int) -> tuple[int, int, int, int]:
    return (v, v, v, 255)


def draw() -> Image.Image:
    img = Image.new("RGBA", (N, N), (0, 0, 0, 0))
    # the rounded square: near black, a little lighter at the top
    bg = Image.new("RGBA", (N, N))
    gd = ImageDraw.Draw(bg)
    for y in range(0, N, S):
        v = int(46 - 28 * y / N)
        gd.rectangle([0, y, N, y + S], fill=_grey(v))
    mask = Image.new("L", (N, N), 0)
    m = 0.06 * N
    ImageDraw.Draw(mask).rounded_rectangle([m, m, N - m, N - m], radius=0.2 * N, fill=255)
    img.paste(bg, (0, 0), mask)
    d = ImageDraw.Draw(img)

    # the field of view
    c, r = 0.5 * N, 0.36 * N
    d.ellipse([c - r, c - r, c + r, c + r], fill=_grey(56))

    # the V: each arm a staircase of square pixels touching edge to edge, darker at the top
    tip = (0.5 * N, 0.69 * N)
    b = 0.13 * N  # one pixel
    greys = {3: 128, 2: 180, 1: 226}
    for side in (-1, 1):
        for k in (3, 2, 1):
            cx = tip[0] + side * k * 0.64 * b
            cy = tip[1] - k * b
            d.rectangle([cx - b / 2, cy - b / 2, cx + b / 2, cy + b / 2], fill=_grey(greys[k]))

    # the point of the V: a white particle, a dark gap, and a thick white ring (its segmentation)
    rr, w = 0.62 * b, int(0.028 * N)
    gap = rr + w / 2 + 0.03 * N
    d.ellipse([tip[0] - gap, tip[1] - gap, tip[0] + gap, tip[1] + gap], fill=_grey(56))
    d.ellipse([tip[0] - rr - w / 2, tip[1] - rr - w / 2, tip[0] + rr + w / 2, tip[1] + rr + w / 2], outline=_grey(255), width=w)
    pr = 0.36 * b
    d.ellipse([tip[0] - pr, tip[1] - pr, tip[0] + pr, tip[1] + pr], fill=_grey(255))
    return img.resize((1024, 1024), Image.LANCZOS)


def main() -> None:
    icon = draw()
    if len(sys.argv) > 2 and sys.argv[1] == "--preview":
        out = Path(sys.argv[2])
        out.mkdir(parents=True, exist_ok=True)
        sizes = (512, 256, 128, 64, 32, 16)
        sheet = Image.new("RGBA", (sum(sizes) + 20 * len(sizes), 512), (236, 236, 236, 255))
        x = 0
        for s in sizes:
            sheet.paste(icon.resize((s, s), Image.LANCZOS), (x, 0))
            x += s + 20
        sheet.save(out / "icon_preview.png")
        print(f"wrote {out}/icon_preview.png")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    icon.save(OUT / "vexel.png")
    icon.save(OUT / "vexel.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    icon.save(OUT / "vexel.icns")
    print(f"wrote {OUT}/vexel.png, vexel.ico, vexel.icns")


if __name__ == "__main__":
    main()
