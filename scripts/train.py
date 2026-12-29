#!/usr/bin/env python3
"""Download the PhiUSIIL dataset, train the model, write metrics.json.

Usage:  python scripts/train.py
The dataset lands in data/ and the model in artifacts/; both are
gitignored. metrics.json at the repo root is the committed record of
the run. A feature-importance chart is written as text SVG to
docs/feature_importance.svg.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sayyad.model import train  # noqa: E402


def write_importance_svg(metrics: dict, path: Path, top: int = 12) -> None:
    rows = metrics["feature_importances"][:top]
    width, row_h, label_w = 720, 26, 220
    height = row_h * len(rows) + 40
    max_value = max(r["importance"] for r in rows) or 1.0
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" font-family="monospace" font-size="13">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        '<text x="10" y="22" font-size="15" font-weight="bold">'
        "Random forest feature importances (top 12)</text>",
    ]
    for i, row in enumerate(rows):
        y = 36 + i * row_h
        bar = (width - label_w - 90) * row["importance"] / max_value
        parts.append(f'<text x="10" y="{y + 14}">{row["feature"]}</text>')
        parts.append(
            f'<rect x="{label_w}" y="{y}" width="{bar:.1f}" height="16" fill="#2563eb"/>'
        )
        parts.append(
            f'<text x="{label_w + bar + 6:.1f}" y="{y + 14}">{row["importance"]:.4f}</text>'
        )
    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


if __name__ == "__main__":
    result = train()
    svg_path = Path(__file__).resolve().parent.parent / "docs" / "feature_importance.svg"
    write_importance_svg(result, svg_path)
    for name, values in result["models"].items():
        print(f"{name}: accuracy={values['accuracy']} precision={values['precision']} "
              f"recall={values['recall']} f1={values['f1']} roc_auc={values['roc_auc']}")
    print(f"Wrote {svg_path}")
