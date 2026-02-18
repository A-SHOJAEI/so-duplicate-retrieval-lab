"""Data pipeline: download and preprocess CQADupStack for retrieval evaluation."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from so_duplicate_retrieval_lab.config import load_config, resolve_path
from so_duplicate_retrieval_lab.data.cqadupstack import build_cqadupstack_splits

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
LOGGER = logging.getLogger(__name__)


def run_data_pipeline(config_path: str) -> None:
    cfg = load_config(config_path)
    data_cfg = cfg["data"]

    processed_dir = resolve_path(cfg, data_cfg["processed_dir"])
    stats = build_cqadupstack_splits(
        hf_dataset=data_cfg["hf_dataset"],
        domain=data_cfg["domain"],
        processed_dir=processed_dir,
        seed=int(cfg.get("seed", 42)),
        max_corpus=data_cfg.get("max_corpus"),
        max_queries=data_cfg.get("max_queries"),
    )
    LOGGER.info("Data pipeline complete. Stats: %s", stats)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build data artifacts for duplicate retrieval.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    args = parser.parse_args()
    run_data_pipeline(args.config)


if __name__ == "__main__":
    main()
