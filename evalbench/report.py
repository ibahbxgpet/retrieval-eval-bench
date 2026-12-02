"""Render an artifact's metrics as a markdown table with confidence intervals."""

from __future__ import annotations


def render_table(artifact: dict) -> str:
    config = artifact["config"]
    lines = [
        f"Results for `{config['dataset']}` ({config['system']}, split `{config['split']}`, "
        f"seed {config['seed']}, split `{artifact['split_digest'][:12]}`).",
        "",
        "| metric | mean | 95% CI |",
        "| --- | --- | --- |",
    ]
    intervals = artifact.get("ci", {})
    for name, value in artifact["metrics"].items():
        low, high = intervals.get(name, (float("nan"), float("nan")))
        lines.append(f"| {name} | {value:.4f} | [{low:.4f}, {high:.4f}] |")
    lines.extend([
        "",
        f"Queries: {len(artifact['rankings'])}. Intervals are percentile bootstrap "
        f"over per-query scores with {artifact['bootstrap']} resamples.",
    ])
    return "\n".join(lines) + "\n"
