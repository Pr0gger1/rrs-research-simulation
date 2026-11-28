"""Reads the experiment CSV files and exposes the numbers quoted in the paper."""

from __future__ import annotations

import csv
import json
import os
from statistics import mean, median
from typing import Dict, Iterator, List, Optional, Tuple

from . import config as C
from .metrics import find_recovery_step

Row = Dict[str, str]
LatencyKey = Tuple[str, int]


class ResultsRepository:
    def __init__(self, directory: str = C.RESULTS):
        self._directory = directory
        self._cache: Dict[str, List[Row]] = {}

    def _read(self, filename: str) -> List[Row]:
        if filename not in self._cache:
            self._cache[filename] = self._load(filename)

        return self._cache[filename]

    def _load(self, filename: str) -> List[Row]:
        path = os.path.join(self._directory, filename)

        if not os.path.exists(path):
            return []

        with open(path, newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    def latency_table(self) -> Dict[LatencyKey, Row]:
        return {(row["condition"], int(row["load"])): row
                for row in self._read("latency_summary.csv")}

    def latency(self, condition: str, load: int, field: str,
                default: str = "n/a") -> str:
        row = self.latency_table().get((condition, load))

        return row[field] if row else default

    def _requests(self, condition: str, load: int) -> Iterator[Row]:
        for row in self._read("latency_raw.csv"):
            if row["condition"] == condition and int(row["load"]) == load:
                yield row

    def _stage_ms(self, row: Row) -> Optional[Dict[str, float]]:
        try:
            return json.loads(row["stage_ms"])
        except (ValueError, TypeError):
            return None

    def stage_median(self, condition: str, load: int, stage: str) -> float:
        values = []

        for row in self._requests(condition, load):
            stages = self._stage_ms(row)

            if stages is not None and stage in stages:
                values.append(float(stages[stage]))

        return float(median(values)) if values else float("nan")

    def stage_share(self, condition: str, load: int, stage: str) -> float:
        shares = []

        for row in self._requests(condition, load):
            stages = self._stage_ms(row)
            latency = float(row["latency_ms"])

            if stages is not None and stage in stages and latency > 0:
                shares.append(float(stages[stage]) / latency)

        return float(median(shares)) if shares else float("nan")

    def trial_median_range(self, condition: str, load: int) -> str:
        """Min-max of the trial-level median latencies."""

        by_trial: Dict[int, List[float]] = {}

        for row in self._requests(condition, load):
            by_trial.setdefault(int(row["trial"]), []).append(float(row["latency_ms"]))

        medians = [median(values) for values in by_trial.values() if values]

        if not medians:
            return "n/a"

        return f"{min(medians):,.0f}–{max(medians):,.0f}"

    def drift_stats(self) -> dict:
        rows = self._read("drift.csv")

        if not rows:
            return {}

        out: dict = {"pre": [], "post": [], "final": [], "recovery": []}

        for seed in sorted({row["seed"] for row in rows}):
            seed_rows = [row for row in rows if row["seed"] == seed]
            pre, post, final, recovery = self._seed_trajectory(seed_rows)

            out["pre"].append(pre)
            out["post"].append(post)
            out["final"].append(final)
            out["recovery"].append(recovery)

        for name in ("pre", "post", "final"):
            out[f"{name}_mean"] = mean(out[name])

        for name in ("pre", "post", "final"):
            out[f"{name}_median"] = median(out[name])

        out["recovery_median"] = median(out["recovery"])
        out["degradation"] = out["pre_mean"] - out["post_mean"]
        out["degradation_median"] = out["pre_median"] - out["post_median"]

        return out

    @staticmethod
    def _seed_trajectory(seed_rows: List[Row]) -> Tuple[float, float, float, int]:
        """Pre-drift, post-drift and final NDCG of one seed, and its recovery step."""

        post_rows = [row for row in seed_rows if row["phase"] == C.POST_DRIFT_PHASE]
        pre = float(seed_rows[0]["batch"])
        trajectory = ((int(row["step"]), float(row["stream"])) for row in post_rows)
        recovery = find_recovery_step(trajectory, pre)

        return (pre,
                float(post_rows[0]["batch"]),
                float(seed_rows[-1]["stream"]),
                C.STREAM_SESSIONS if recovery is None else recovery)

    def _fairness_rows(self, penalty: float) -> List[Row]:
        return [row for row in self._read("fairness.csv")
                if abs(float(row["lambda"]) - penalty) < 1e-9]

    def fairness_stats(self, penalty: float = 0.2) -> dict:
        rows = self._fairness_rows(penalty)

        if not rows:
            return {}

        def average(column: str) -> float:
            return mean(float(row[column]) for row in rows)

        return {
            "ndcg_plain": average("ndcg_plain"),
            "ndcg_alloc": average("ndcg_alloc"),
            "delta": average("ndcg_delta"),
            "gini_plain": average("gini_plain"),
            "gini_alloc": average("gini_alloc"),
            "n": len(rows),
        }

    def fair_seed_deltas(self, penalty: float = 0.2) -> str:
        """Per-seed NDCG changes, formatted for the Results paragraph."""

        rows = sorted(self._fairness_rows(penalty), key=lambda row: int(row["seed"]))

        return ", ".join(f"{float(row['ndcg_delta']):+.3f}" for row in rows)

    def validator_rows(self) -> List[Row]:
        return self._read("validator.csv")

    def all_numbers(self) -> dict:
        return {
            "latency": self.latency_table(),
            "drift": self.drift_stats(),
            "fairness": {p: self.fairness_stats(p) for p in (0.05, 0.1, 0.2)},
            "validator": self.validator_rows(),
        }


_repository = ResultsRepository()

latency_table = _repository.latency_table
latency = _repository.latency
stage_median = _repository.stage_median
stage_share = _repository.stage_share
trial_median_range = _repository.trial_median_range
drift_stats = _repository.drift_stats
fairness_stats = _repository.fairness_stats
fair_seed_deltas = _repository.fair_seed_deltas
validator_rows = _repository.validator_rows
all_numbers = _repository.all_numbers
