"""Draw the Vexel application icon: ``uv run python scripts/make_icon.py``.

Writes ``src/vexel/ui/assets/vexel.png`` (1024 px; the window and Dock/taskbar icon),
``vexel.ico`` (Windows installers) and ``vexel.icns`` (macOS app bundles). The design: a
blue rounded square, a white "V" whose arms are built from pixel blocks (the image), and a
cyan ring at its point with a measuring tick (the analysis).
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parents[1] / "src" / "vexel" / "ui" / "assets"
S = 4  # supersampling
N = 1024 * S


def _lerp(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    return tuple(int(round(x + (y - x) * t)) for x, y in zip(a, b))  # type: ignore[return-value]


def draw() -> Image.Image:
    img = Image.new("RGBA", (N, N), (0, 0, 0, 0))
    # background: rounded square, diagonal blue -> indigo gradient
    grad = Image.new("RGBA", (N, N))
    top, bottom = (59, 130, 246), (49, 46, 129)
    gd = ImageDraw.Draw(grad)
    for y in range(0, N, S):
        gd.rectangle([0, y, N, y + S], fill=(*_lerp(top, bottom, y / N), 255))
    mask = Image.new("L", (N, N), 0)
    m = 0.06 * N
    ImageDraw.Draw(mask).rounded_rectangle([m, m, N - m, N - m], radius=0.2 * N, fill=255)
    img.paste(grad, (0, 0), mask)
    d = ImageDraw.Draw(img)
    # the V from pixel blocks: two arms of squares, shrinking towards the point
    tip = (0.5 * N, 0.74 * N)
    for side in (-1, 1):
        start = (0.5 * N + side * 0.27 * N, 0.25 * N)
        steps = 5
        for i in range(steps):
            t = i / (steps - 1)
            cx = start[0] + (tip[0] - start[0]) * t
            cy = start[1] + (tip[1] - start[1]) * t
            half = (0.058 - 0.026 * t) * N
            alpha = 255
            d.rounded_rectangle([cx - half, cy - half, cx + half, cy + half], radius=0.18 * half, fill=(255, 255, 255, alpha))
    # the measurement: a cyan ring around the point, and a tick across it
    r = 0.085 * N
    w = int(0.022 * N)
    d.ellipse([tip[0] - r, tip[1] - r, tip[0] + r, tip[1] + r], outline=(34, 211, 238, 255), width=w)
    y = tip[1] + r + 0.06 * N
    d.line([tip[0] - r, y, tip[0] + r, y], fill=(34, 211, 238, 255), width=w)
    for x in (tip[0] - r, tip[0] + r):
        d.line([x, y - 0.03 * N, x, y + 0.03 * N], fill=(34, 211, 238, 255), width=w)
    return img.resize((1024, 1024), Image.LANCZOS)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    icon = draw()
    icon.save(OUT / "vexel.png")
    icon.save(OUT / "vexel.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    icon.save(OUT / "vexel.icns")
    print(f"wrote {OUT}/vexel.png, vexel.ico, vexel.icns")


if __name__ == "__main__":
    main()
