"""Draws docs/steps.svg from results/benchmark_cuda.json: what each optimisation brings."""
import json
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BLUE, INK, GRAY, AXIS = "#257de0", "#191919", "#666666", "#c2c2c2"
TOP, BAND, BAR, WIDTH = 96, 32, 18, 200            # WIDTH: length of the longest bar
PANELS = (("reading", "Reading a prompt", 210), ("writing", "Writing", 490))    # and where it starts


def draw(steps, device):
    """steps: name of the version -> tokens per second for reading and writing"""
    bottom = TOP + BAND * len(steps)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 {bottom + 20}" width="760" height="{bottom + 20}" '
           'font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif" font-size="13" role="img">',
           "<title>Tokens per second after each optimisation of the compiler</title>",
           f'<rect width="760" height="{bottom + 20}" fill="#ffffff"/>',
           f'<text x="20" y="30" font-size="17" font-weight="600" fill="{INK}">What each optimisation brings</text>',
           f'<text x="20" y="50" fill="{GRAY}">SmolLM2-135M on a {escape(device)}, tokens per second, higher is better. '
           "Each half has its own scale.</text>"]
    for i, name in enumerate(steps):
        svg.append(f'<text x="200" y="{TOP + BAND * i + 21}" text-anchor="end" fill="{INK}">{escape(name)}</text>')
    for key, title, left in PANELS:
        most = max(speed[key] for speed in steps.values())
        svg.append(f'<text x="{left}" y="{TOP - 10}" font-weight="600" fill="{INK}">{title}</text>'
                   f'<path d="M{left} {TOP}V{bottom}" stroke="{AXIS}"/>')
        for i, speed in enumerate(steps.values()):
            y, width = TOP + BAND * i + (BAND - BAR) / 2, WIDTH * speed[key] / most
            svg.append(f'<rect x="{left}" y="{y}" width="{width:.1f}" height="{BAR}" rx="3" fill="{BLUE}"/>'
                       f'<text x="{left + width + 7:.1f}" y="{y + 14}" fill="{INK}">{speed[key]:,.0f}</text>')
    return "\n".join(svg + ["</svg>"]) + "\n"


if __name__ == "__main__":
    measured = json.loads((ROOT / "results/benchmark_cuda.json").read_text())
    (ROOT / "docs/steps.svg").write_text(draw(measured["llm"], measured["device"]))
