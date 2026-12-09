"""Logs a run's information, config, per-step metrics, and final results"""

import json
from datetime import datetime
from pathlib import Path

import yaml


class RunLogger:
    """Saves a run's config, per-step metrics and final results under runs/<id>/."""

    def __init__(self, name: str, config: dict, root: str = "runs"):
        self.dir = Path(root) / f"{datetime.now():%Y%m%d-%H%M%S}_{name}"
        self.dir.mkdir(parents=True)
        with open(self.dir / "config.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(config, f, sort_keys=False)

    def log(self, **metrics) -> None:
        with open(self.dir / "metrics.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(metrics) + "\n")

    def finish(self, results: dict) -> None:
        with open(self.dir / "results.json", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
