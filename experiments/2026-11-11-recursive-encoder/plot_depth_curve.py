"""The depth curve figure: Arm L at K = 1..5 minus P, with paired 95% intervals.

Reads `readout.json` and writes `figures/depth-curve.svg` (standard library only; the
shared venv has no plotting package). Two panels on their own axes, one series each:
COCO-1000 content-token NLL (lower is better) and its shuffled-image gap (higher is
better), each against P on the same bootstrap draws, with P's 0.012-nat margin shaded.

  python -I experiments/2026-11-11-recursive-encoder/plot_depth_curve.py
"""

from __future__ import annotations

import json
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
SURFACE, INK, INK_2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984"
SERIES, BAND, RULE = "#2a78d6", "#ecebe7", "#b9b8b2"
MARGIN = 0.012
PANELS = (
    ("COCO-1000 content-token NLL", "Arm L − P, nats (lower is better)", (-0.016, 0.016)),
    ("COCO-1000 content-token shuffled gap", "Arm L − P, nats (higher is better)", (-0.02, 0.028)),
)
WIDTH, HEIGHT = 850, 330
PANEL_W, TOP, BOTTOM, LEFT = 330, 58, 262, 78


def panel(x0: float, title: str, axis: str, span: tuple[float, float], rows: list) -> list[str]:
    low, high = span

    def y(value: float) -> float:
        return BOTTOM - (value - low) / (high - low) * (BOTTOM - TOP)

    def x(depth: int) -> float:
        return x0 + (depth - 0.5) / 5 * PANEL_W

    out = [
        f'<text x="{x0}" y="26" font-size="14" font-weight="600" fill="{INK}">{escape(title)}</text>',
        f'<rect x="{x0}" y="{y(MARGIN):.1f}" width="{PANEL_W}" height="{y(-MARGIN) - y(MARGIN):.1f}" fill="{BAND}"/>',
        f'<text x="{x0 + PANEL_W - 4}" y="{y(-MARGIN) - 5:.1f}" font-size="10.5" text-anchor="end" fill="{INK_2}">±0.012 margin</text>',
    ]
    step = 0.004 if high - low <= 0.032 else 0.008
    tick = round(low / step) * step
    while tick <= high + 1e-12:
        if tick >= low - 1e-12:
            weight = INK_2 if abs(tick) < 1e-12 else RULE
            width = 1.5 if abs(tick) < 1e-12 else 0.75
            out.append(
                f'<line x1="{x0}" x2="{x0 + PANEL_W}" y1="{y(tick):.1f}" y2="{y(tick):.1f}" stroke="{weight}" stroke-width="{width}"/>'
            )
            out.append(
                f'<text x="{x0 - 8}" y="{y(tick) + 4:.1f}" font-size="11" text-anchor="end" fill="{INK_2}">{tick:+.3f}</text>'
            )
        tick += step
    out.append(
        f'<text transform="translate({x0 - 58},{(TOP + BOTTOM) / 2}) rotate(-90)" font-size="11" text-anchor="middle" fill="{INK_2}">{escape(axis)}</text>'
    )
    for depth, (diff, (ci_low, ci_high)) in enumerate(rows, start=1):
        cx = x(depth)
        label = f"K = {depth}: {diff:+.4f} [{ci_low:+.4f}, {ci_high:+.4f}] nats against P"
        out.append(
            f"<g><title>{escape(label)}</title>"
            f'<line x1="{cx:.1f}" x2="{cx:.1f}" y1="{y(ci_low):.1f}" y2="{y(ci_high):.1f}" stroke="{SERIES}" stroke-width="2" stroke-linecap="round"/>'
            f'<circle cx="{cx:.1f}" cy="{y(diff):.1f}" r="5" fill="{SERIES}" stroke="{SURFACE}" stroke-width="2"/></g>'
        )
        out.append(
            f'<text x="{cx:.1f}" y="{BOTTOM + 18}" font-size="11.5" text-anchor="middle" fill="{INK}">K = {depth}</text>'
        )
        if depth in (1, 3):
            out.append(
                f'<text x="{cx + 9:.1f}" y="{y(diff) + 4:.1f}" font-size="10.5" fill="{INK}">{diff:+.4f}</text>'
            )
    out.append(
        f'<text x="{x(3):.1f}" y="{BOTTOM + 33}" font-size="10.5" text-anchor="middle" fill="{MUTED}">trained depth</text>'
    )
    return out


def main() -> None:
    readout = json.loads((HERE / "readout.json").read_text())
    body = [
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="{SURFACE}"/>',
    ]
    for index, (name, axis, span) in enumerate(PANELS):
        contrasts = readout["measurements"][name]["contrasts"]
        rows = [
            (contrasts[f"k{k} - p"]["difference"], contrasts[f"k{k} - p"]["ci95"])
            for k in range(1, 6)
        ]
        body += panel(LEFT + index * (PANEL_W + 82), name, axis, span, rows)
    body.append(
        f'<text x="{LEFT}" y="{HEIGHT - 12}" font-size="10.5" fill="{MUTED}">'
        "Same checkpoint at each encoding depth K; paired 95% intervals, 10,000 bootstrap "
        "draws of 1,000 COCO images, against P.</text>"
    )
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
        f'viewBox="0 0 {WIDTH} {HEIGHT}" font-family="Inter, Helvetica, Arial, sans-serif" '
        'role="img" aria-labelledby="t"><title id="t">Arm L depth curve: COCO-1000 content '
        "NLL and shuffled gap at K = 1 to 5, minus P</title>" + "".join(body) + "</svg>\n"
    )
    out = HERE / "figures/depth-curve.svg"
    out.write_text(svg, encoding="utf-8")
    print(f"wrote {out.relative_to(HERE)}")


if __name__ == "__main__":
    main()
