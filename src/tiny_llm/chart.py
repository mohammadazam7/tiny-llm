"""Draw the validation loss of several runs as one SVG, with no plotting library.

The comparison table says where each run ended up. The curves say how: a model that
memorises turns upward, one that is still learning is still falling at the right edge.
The chart is plain SVG text so that it can be committed, diffed and shown in a README
without adding a dependency to a project whose point is that nothing is hidden.

One line per run, validation loss against step, each labelled at its right end and
marked with a dot at its best evaluation. Training loss is left out on purpose: with
dropout it is measured with dropout on, so drawing it next to the others would invite
a comparison the numbers do not support.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from xml.sax.saxutils import escape

# Okabe and Ito's palette: distinguishable with the common forms of colour blindness.
COLOURS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000")
WIDTH, HEIGHT = 840, 420
LEFT, RIGHT, TOP, BOTTOM = 64, 250, 48, 52


class ChartError(ValueError):
    """The curves cannot be drawn."""


@dataclass(frozen=True)
class Curve:
    name: str
    steps: tuple[int, ...]
    losses: tuple[float, ...]


def _ticks(low: float, high: float, target: int = 5) -> list[float]:
    """Round tick values covering [low, high], about ``target`` of them."""
    span = high - low
    step = 10.0
    for candidate in (0.01, 0.02, 0.05, 0.1, 0.2, 0.25, 0.5, 1.0, 2.0, 5.0):
        if span / candidate <= target + 1:
            step = candidate
            break
    first = int(low / step) * step
    ticks = [round(first + i * step, 6) for i in range(int(span / step) + 3)]
    return [t for t in ticks if low - 1e-9 <= t <= high + 1e-9]


def loss_chart(curves: Sequence[Curve], *, title: str = "Validation loss") -> str:
    """The SVG document as text."""
    if not curves:
        raise ChartError("there is nothing to draw")
    if len(curves) > len(COLOURS):
        raise ChartError(f"at most {len(COLOURS)} runs fit on one chart")
    for curve in curves:
        if len(curve.steps) != len(curve.losses) or len(curve.steps) < 2:
            raise ChartError(f"{curve.name} needs at least two evaluations to draw a line")
    last_step = max(c.steps[-1] for c in curves)
    first_step = min(c.steps[0] for c in curves)
    lowest = min(min(c.losses) for c in curves)
    highest = max(max(c.losses) for c in curves)
    pad = (highest - lowest) * 0.06 or 0.1
    low, high = lowest - pad, highest + pad
    plot_w, plot_h = WIDTH - LEFT - RIGHT, HEIGHT - TOP - BOTTOM

    def x(step: float) -> float:
        return LEFT + (step - first_step) / max(last_step - first_step, 1) * plot_w

    def y(loss: float) -> float:
        return TOP + (high - loss) / (high - low) * plot_h

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" '
        f'width="{WIDTH}" height="{HEIGHT}" role="img" font-family="sans-serif" font-size="12">',
        f"<title>{escape(title)}</title>",
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="#ffffff"/>',
        f'<text x="{LEFT}" y="22" font-size="14" font-weight="bold" fill="#222222">'
        f"{escape(title)}</text>",
        f'<text x="{LEFT}" y="38" fill="#555555">'
        "The dot is each run's best evaluation; its value is in brackets.</text>",
    ]
    for tick in _ticks(low, high):
        out.append(
            f'<line x1="{LEFT}" x2="{LEFT + plot_w}" y1="{y(tick):.1f}" y2="{y(tick):.1f}" '
            f'stroke="#dddddd"/>'
            f'<text x="{LEFT - 8}" y="{y(tick) + 4:.1f}" text-anchor="end" fill="#555555">'
            f"{tick:.2f}</text>"
        )
    for step in sorted({first_step, last_step, *curves[0].steps[1::2]}):
        out.append(
            f'<text x="{x(step):.1f}" y="{TOP + plot_h + 18}" text-anchor="middle" '
            f'fill="#555555">{step:,}</text>'
        )
    out.append(
        f'<text x="{LEFT + plot_w / 2:.1f}" y="{HEIGHT - 10}" text-anchor="middle" '
        f'fill="#222222">training step</text>'
        f'<text x="16" y="{TOP + plot_h / 2:.1f}" text-anchor="middle" fill="#222222" '
        f'transform="rotate(-90 16 {TOP + plot_h / 2:.1f})">nats per token</text>'
    )
    # Labels sit at the right end of each line; nudge them apart when lines end close together.
    ends = sorted(range(len(curves)), key=lambda i: y(curves[i].losses[-1]))
    label_y: dict[int, float] = {}
    previous = -1e9
    for index in ends:
        position = max(y(curves[index].losses[-1]) + 4, previous + 14)
        label_y[index] = previous = position
    for index, curve in enumerate(curves):
        colour = COLOURS[index]
        points = " ".join(
            f"{x(s):.1f},{y(v):.1f}" for s, v in zip(curve.steps, curve.losses, strict=True)
        )
        best = min(range(len(curve.losses)), key=lambda i: (curve.losses[i], curve.steps[i]))
        out.append(
            f'<polyline points="{points}" fill="none" stroke="{colour}" stroke-width="2" '
            f'stroke-linejoin="round"/>'
            f'<circle cx="{x(curve.steps[best]):.1f}" cy="{y(curve.losses[best]):.1f}" r="4" '
            f'fill="{colour}"><title>{escape(curve.name)}: best {curve.losses[best]:.3f} at step '
            f"{curve.steps[best]:,}</title></circle>"
            f'<text x="{LEFT + plot_w + 8}" y="{label_y[index]:.1f}" fill="{colour}">'
            f"{escape(curve.name)} ({curve.losses[best]:.3f})</text>"
        )
    out.append("</svg>")
    return "\n".join(out) + "\n"
