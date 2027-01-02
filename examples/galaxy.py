"""Draw three simulated galaxies using the named NumPy generator."""

import argparse
from pathlib import Path

import numpy as np

from scitex_repro import RandomStateManager

SEEDS = (42, 42, 7)
SIZE = 600


def simulate(seed):
    rng = RandomStateManager(seed=seed).get_np_generator("galaxy")
    rotation, winding, orientation, inclination, color = rng.random(5)

    # Scatter stars along spiral arms, with more stars near the center.
    arm_count = 2 if winding < 0.75 else 3
    arm = rng.integers(0, arm_count, 3400)
    radius = rng.random(3400) ** 0.75
    angle = (rotation + arm / arm_count) * 2 * np.pi + (2.6 + 2.4 * winding) * radius
    angle += rng.normal(0, 0.10 + 0.13 * radius)
    x = radius * np.cos(angle)
    y = radius * np.sin(angle)

    # Add a compact center and a faint field around the spiral.
    x = np.concatenate([x, rng.normal(0, 0.085, 650), rng.uniform(-0.7, 0.7, 240)])
    y = np.concatenate([y, rng.normal(0, 0.085, 650), rng.uniform(-0.7, 0.7, 240)])
    # Tilt the galaxy and turn it in the plane of the picture.
    y *= np.clip(2 * inclination, 0.35, 1)
    tilt = orientation * 2 * np.pi
    x, y = x * np.cos(tilt) - y * np.sin(tilt), x * np.sin(tilt) + y * np.cos(tilt)

    palette = "#254794" if color < 0.5 else "#86432d"
    star_color = np.where(rng.random(x.size) < 0.19, "#c27922", palette)
    sizes = np.clip(rng.lognormal(-0.02, 0.60, size=x.size), 0.50, 3.20)
    return x, y, sizes, star_color


def draw_galaxy(seed):
    x, y, sizes, colors = simulate(seed)
    center = SIZE / 2
    scale = center - 18
    circles = "\n".join(
        f'<circle cx="{center + scale * px:.2f}" cy="{center + scale * py:.2f}" '
        f'r="{size:.2f}" fill="{color}"/>'
        for px, py, size, color in zip(x, y, sizes, colors, strict=True)
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {SIZE} {SIZE}">\n'
        f"<title>Simulated galaxy, seed {seed}</title>\n"
        '<defs><radialGradient id="sky">'
        '<stop stop-color="#ffe9c0"/><stop offset=".30" stop-color="#f2e9fc"/>'
        '<stop offset="1" stop-color="#f8faff"/></radialGradient></defs>\n'
        f'<rect width="{SIZE}" height="{SIZE}" fill="url(#sky)" rx="30"/>\n'
        f'<g opacity=".80">\n{circles}\n</g>\n</svg>\n'
    )


def comparison():
    labels = ("42", "42（もう一度）", "7")
    figures = "\n".join(
        f'<figure><img src="galaxy-{index}.svg" alt="ランダムシード {seed} の銀河">'
        f"<figcaption>ランダムシード <strong>{label}</strong></figcaption></figure>"
        for index, (seed, label) in enumerate(zip(SEEDS, labels, strict=True), 1)
    )
    return f"""<!doctype html>
<html lang="ja"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>プログラムが作った図</title>
<style>
* {{box-sizing:border-box}}
body {{margin:0;background:white;color:#142f49;font:1em system-ui,sans-serif}}
main {{max-width:1884px;margin:auto;padding:32px 44px;text-align:center}}
h1 {{font-size:clamp(1.5rem,3.2vw,3.5rem);margin:0 0 24px}}
section {{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:26px}}
figure {{margin:0;min-width:0}}
img {{width:100%;display:block}}
figcaption {{padding:16px 0;font-size:clamp(.85rem,2vw,2.4rem)}}
@media (max-width:560px) {{main {{padding:16px}} section {{gap:8px}}}}
</style>
<main><h1>プログラムが作った図</h1><section>{figures}</section></main>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=Path("galaxies"))
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=True)

    pictures = [draw_galaxy(seed) for seed in SEEDS]
    for index, picture in enumerate(pictures, 1):
        (out / f"galaxy-{index}.svg").write_text(picture, encoding="utf-8")
    (out / "galaxies.html").write_text(comparison(), encoding="utf-8")

    print("Random seeds:", *SEEDS)
    print("Same picture for the two seed-42 runs:", pictures[0] == pictures[1])
    print("Different picture for seed 7:", pictures[0] != pictures[2])


if __name__ == "__main__":
    main()
