"""Render a dependency-light reliability diagram using aggregate bins."""

import sys
from pathlib import Path

import pandas as pd


def draw(root):
    rows = pd.read_csv(root / "reliability.csv")
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 540 420" role="img" aria-label="NCAAB home win calibration on 7353 development games"><rect width="540" height="420" fill="#fff"/><g font-family="sans-serif" font-size="13" fill="#183043"><text x="24" y="25" font-size="17">NCAAB • Home win reliability</text>'
    ]
    for i in range(6):
        x = 60 + 60 * i
        y = 350 - 60 * i
        svg.append(
            f'<path d="M60 {y}H360 M{x} 50V350" stroke="#e1e8ec"/><text x="32" y="{y + 4}">{i / 5:.1f}</text><text x="{x - 8}" y="371">{i / 5:.1f}</text>'
        )
    svg.append(
        '<path d="M60 350L360 50" stroke="#53657a" stroke-dasharray="4,4"/><text x="145" y="400">Mean forecast</text><text transform="translate(19 255)rotate(-90)">Observed rate</text>'
    )
    for i, (model, label, color) in enumerate(
        [
            ("incumbent", "V8", "#946319"),
            ("possession", "Possession v3", "#0060b0"),
            ("empirical", "Empirical v3", "#007b55"),
        ]
    ):
        d = rows[(rows.scope == "full") & (rows.model == model)]
        svg.append(f'<text x="390" y="{95 + 26 * i}" fill="{color}">{label}</text>')
        for r in d.itertuples():
            svg.append(
                f'<circle cx="{60 + 300 * r.p}" cy="{350 - 300 * r.y}" r="4" fill="{color}" opacity=".78"><title>{label} n={r.n} mean {r.p:.3f} observed {r.y:.3f}</title></circle>'
            )
    (root / "reliability.svg").write_text("\n".join(svg + ["</g></svg>"]))


if __name__ == "__main__":
    draw(Path(sys.argv[1]))
