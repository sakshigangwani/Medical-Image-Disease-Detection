"""The one deliverable: a single results table aggregated across all runs.

Each evaluation appends a row keyed by model name; ``render_markdown`` produces
the table that goes at the top of the README.
"""
from __future__ import annotations

import json
from pathlib import Path

# Canonical row order matching the project spec's results table.
ROW_ORDER = [
    "Majority class",
    "CNN from scratch",
    "EfficientNet-B0 (frozen)",
    "EfficientNet-B0 (fine-tuned)",
    "+ focal loss",
    "+ Grad-CAM-guided augmentation",
]


def update_results(path: str | Path, model_name: str, metrics: dict) -> dict:
    """Insert/replace one model's row in the results JSON and return the table."""
    path = Path(path)
    table = {}
    if path.exists():
        table = json.loads(path.read_text())
    table[model_name] = {
        "acc": round(metrics["accuracy"], 3),
        "recall": round(metrics["recall"], 3),
        "precision": round(metrics["precision"], 3),
        "f1": round(metrics["f1"], 3),
        "auc": round(metrics["auc"], 3),
        "threshold": round(metrics.get("threshold", 0.5), 2),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(table, indent=2))
    return table


def render_markdown(path: str | Path) -> str:
    """Render the results JSON as a GitHub-flavored Markdown table."""
    path = Path(path)
    table = json.loads(path.read_text()) if path.exists() else {}

    header = "| Model | Acc | Recall | Prec | F1 | AUC |\n|---|---|---|---|---|---|"
    lines = [header]
    seen = set()
    for name in ROW_ORDER + [k for k in table if k not in ROW_ORDER]:
        if name in seen:
            continue
        seen.add(name)
        r = table.get(name)
        if r is None:
            lines.append(f"| {name} | — | — | — | — | — |")
        else:
            lines.append(
                f"| {name} | {r['acc']:.2f} | {r['recall']:.2f} | "
                f"{r['precision']:.2f} | {r['f1']:.2f} | {r['auc']:.2f} |"
            )
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Print the results table as Markdown.")
    parser.add_argument("--path", default="reports/results.json")
    print(render_markdown(parser.parse_args().path))
