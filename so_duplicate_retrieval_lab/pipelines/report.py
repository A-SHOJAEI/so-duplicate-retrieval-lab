"""Generate a markdown report from evaluation results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from so_duplicate_retrieval_lab.config import load_config, resolve_path
from so_duplicate_retrieval_lab.utils.io import ensure_dir


def _fmt(x: float) -> str:
    return f"{x:.4f}"


def run_report(config_path: str) -> None:
    cfg = load_config(config_path)
    artifacts_dir = ensure_dir(resolve_path(cfg, cfg["artifacts_dir"]))
    results_path = artifacts_dir / "results.json"
    if not results_path.exists():
        raise FileNotFoundError(f"Missing results file: {results_path}")

    with results_path.open("r", encoding="utf-8") as fh:
        results = json.load(fh)

    systems = results["systems"]
    ordered = [
        name
        for name in [
            "bm25_baseline",
            "sbert_baseline",
            "dual_encoder_graph",
            "ablation_contrastive_only",
        ]
        if name in systems
    ]

    lines = []
    lines.append("# Experiment Report")
    lines.append("")
    lines.append(f"- Generated: {results['generated_at_utc']}")
    lines.append(f"- Config: `{results['config']}`")
    lines.append(f"- Split: `{results['split']}`")
    lines.append(f"- Corpus size: {results.get('num_corpus', 'N/A')}")
    lines.append(f"- Test queries: {results['num_queries']}")
    lines.append("")
    lines.append("## Systems")
    lines.append("")
    for name in ordered:
        lines.append(f"- `{name}`: {systems[name]['description']}")
    lines.append("")

    lines.append("## Metrics")
    lines.append("")
    lines.append(
        "| System | MRR@10 | Recall@1 | Recall@10 | Recall@50 | nDCG@10 | MAP"
        " | Precision@1 | p95 latency (ms/query) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name in ordered:
        m = systems[name]["metrics"]
        lines.append(
            f"| {name} | {_fmt(m['MRR@10'])} | {_fmt(m['Recall@1'])}"
            f" | {_fmt(m['Recall@10'])} | {_fmt(m['Recall@50'])}"
            f" | {_fmt(m['nDCG@10'])} | {_fmt(m['MAP'])}"
            f" | {_fmt(m['Precision@1'])}"
            f" | {_fmt(m['p95_latency_ms/query'])} |"
        )
    lines.append("")

    lines.append("## Paired Bootstrap 95% CI")
    lines.append("")
    for name in ordered:
        ci = systems[name]["paired_bootstrap_95ci"]
        lines.append(
            f"- `{name}`: MRR@10 [{_fmt(ci['MRR@10']['low'])},"
            f" {_fmt(ci['MRR@10']['high'])}],"
            f" Recall@10 [{_fmt(ci['Recall@10']['low'])},"
            f" {_fmt(ci['Recall@10']['high'])}]"
        )

    report_path = artifacts_dir / "report.md"
    with report_path.open("w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build markdown report from results.json"
    )
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    args = parser.parse_args()
    run_report(args.config)


if __name__ == "__main__":
    main()
