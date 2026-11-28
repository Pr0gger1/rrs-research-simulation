"""Experiment drivers: preference drift, provider fairness, validator and latency."""

from __future__ import annotations

import asyncio
import csv
import json
import os
import random
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import config as C
from .metrics import ndcg_gain, percentile, provider_exposure_gini, rank_of
from .progress import EtaEstimator, ProgressLog, format_duration
from .ranker import ContentRanker, DriftObserver, DriftPoint, DriftReplay
from .service import (BalancedExposureAllocator, BatchPipeline, OfferValidator,
                      Pipeline, Request, ServingPipeline, StubGenerator,
                      TemplateGenerator, compose_offer)
from .workload import Item, Session, Workload

BATCH = "B"
STREAM_TEMPLATE = "RT-S"
CONDITIONS = (BATCH, STREAM_TEMPLATE, "RT-G", "RT-G+C", "RT-E")


def write_csv(filename: str, rows: List[dict],
              fieldnames: Optional[Sequence[str]] = None) -> str:
    path = os.path.join(C.RESULTS, filename)

    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames or list(rows[0]))

        writer.writeheader()
        writer.writerows(rows)

    return path


class Experiment(ABC):
    name: str

    def __init__(self, log: ProgressLog):
        self._log = log

    @abstractmethod
    def run(self) -> List[dict]:
        """Run the experiment, write its CSV and return the result rows."""

    def _say(self, message: str) -> None:
        self._log.info(self.name, message)

    def _save(self, filename: str, rows: List[dict]) -> str:
        path = write_csv(filename, rows)

        self._say(f"wrote {path} ({len(rows)} rows)")

        return path


class DriftProgressObserver(DriftObserver):
    def __init__(self, say: Callable[[str], None], seed: int, total_sessions: int):
        self._say = say
        self._seed = seed
        self._total = total_sessions

    def on_baseline(self, pre_ndcg: float, post_ndcg: float) -> None:
        self._say(f"seed {self._seed}: model trained; NDCG@10 before the shift "
                  f"{pre_ndcg:.4f}, right after {post_ndcg:.4f}; "
                  f"replaying {self._total} sessions")

    def on_point(self, point: DriftPoint) -> None:
        if point.step % C.DRIFT_LOG_EVERY == 0:
            self._say(f"seed {self._seed}: {point.step}/{self._total} sessions, "
                      f"streaming NDCG@10 {point.stream:.4f} "
                      f"(frozen batch {point.batch:.4f})")


class DriftExperiment(Experiment):
    name = "drift"

    def run(self) -> List[dict]:
        rows: List[dict] = []

        for index, seed in enumerate(C.DRIFT_SEEDS, start=1):
            prefix = f"seed {seed} ({index}/{len(C.DRIFT_SEEDS)})"

            self._say(f"{prefix}: generating the workload")

            workload = Workload(seed=seed)
            observer = DriftProgressObserver(self._say, seed, len(workload.split.stream))
            points, summary = DriftReplay(workload, observer).run()

            rows.extend({**asdict(point), "seed": seed} for point in points)
            self._say(f"{prefix}: finished, recovery after "
                      f"{summary.recovery_sessions} sessions, final streaming "
                      f"NDCG@10 {summary.post_stream_ndcg:.4f}")

        self._save("drift.csv", rows)

        return rows


@dataclass(frozen=True)
class FairnessOutcome:
    ndcg_plain: float
    ndcg_balanced: float
    gini_plain: float
    gini_balanced: float


class ExposureBalancingEvaluation:
    """Compares plain top-10 lists with lists re-ranked by a global exposure penalty."""

    def __init__(self, ranker: ContentRanker):
        self._ranker = ranker
        self._providers = ranker.catalog.provider

    def evaluate(self, sessions: Sequence[Session], penalty: float) -> FairnessOutcome:
        n_providers = int(self._providers.max()) + 1
        allocator = BalancedExposureAllocator(
            self._providers, penalty,
            target=len(sessions) * C.TOP_K / n_providers)
        plain_lists: Dict[int, List[int]] = {}
        balanced_lists: Dict[int, List[int]] = {}
        plain_gains: List[float] = []
        balanced_gains: List[float] = []

        for session in sessions:
            scores = self._ranker.scores(session.user)
            candidates = self._candidates(scores, session)
            plain = candidates[:C.TOP_K]
            balanced = allocator.allocate(candidates, scores)
            plain_lists[session.user] = plain
            balanced_lists[session.user] = balanced

            plain_gains.append(ndcg_gain(rank_of(plain, session.target)))
            balanced_gains.append(ndcg_gain(rank_of(balanced, session.target)))

        return FairnessOutcome(
            ndcg_plain=float(np.mean(plain_gains)),
            ndcg_balanced=float(np.mean(balanced_gains)),
            gini_plain=provider_exposure_gini(plain_lists, self._providers),
            gini_balanced=provider_exposure_gini(balanced_lists, self._providers))

    @staticmethod
    def _candidates(scores: np.ndarray, session: Session) -> List[int]:
        context = set(session.items[:-1])
        top = np.argsort(-scores)[:C.CANDIDATE_POOL]

        return [int(item) for item in top if item not in context]


class FairnessExperiment(Experiment):
    name = "fairness"

    def run(self) -> List[dict]:
        rows: List[dict] = []
        eta = EtaEstimator(len(C.DRIFT_SEEDS) * len(C.FAIRNESS_LAMBDAS))

        for seed in C.DRIFT_SEEDS:
            self._say(f"seed {seed}: generating the workload and fitting the ranker")

            workload = Workload(seed=seed)
            evaluation = ExposureBalancingEvaluation(ContentRanker.fit(workload))

            for penalty in C.FAIRNESS_LAMBDAS:
                outcome = evaluation.evaluate(workload.split.pre_eval, penalty)

                rows.append(self._row(seed, penalty, outcome))
                eta.complete_step()
                self._say(self._describe(seed, penalty, outcome, eta))

        self._save("fairness.csv", rows)

        return rows

    @staticmethod
    def _describe(seed: int, penalty: float, outcome: FairnessOutcome,
                  eta: EtaEstimator) -> str:
        return (f"seed {seed}, lambda {penalty:.2f}: "
                f"NDCG@10 {outcome.ndcg_plain:.4f} -> {outcome.ndcg_balanced:.4f}, "
                f"provider Gini {outcome.gini_plain:.4f} -> {outcome.gini_balanced:.4f} "
                f"[{eta.describe('evaluations')}]")

    @staticmethod
    def _row(seed: int, penalty: float, outcome: FairnessOutcome) -> dict:
        return {
            "seed": seed,
            "lambda": penalty,
            "ndcg_plain": round(outcome.ndcg_plain, 4),
            "ndcg_alloc": round(outcome.ndcg_balanced, 4),
            "ndcg_delta": round(outcome.ndcg_balanced - outcome.ndcg_plain, 4),
            "gini_plain": round(outcome.gini_plain, 4),
            "gini_alloc": round(outcome.gini_balanced, 4),
        }


class ValidatorExperiment(Experiment):
    """Checks the guardrail on constructed valid and invalid offers."""

    name = "validator"

    def __init__(self, log: ProgressLog):
        super().__init__(log)

        # (kind, number of cases, offer builder, should the validator accept it)
        self._plan: List[Tuple[str, int, Callable[[Item], str], bool]] = [
            ("valid", 1_000, compose_offer, True),
            ("price_error", 1_000, self._wrong_price, False),
            ("banned_claim", 200, self._banned_claim, False),
            ("over_length", 200, self._over_length, False),
        ]

    def run(self) -> List[dict]:
        self._say("generating the catalog")

        items = Workload().catalog.items
        validator = OfferValidator()
        rng = random.Random(C.SEED)
        rows: List[dict] = []

        for kind, count, build, expected_valid in self._plan:
            correct = self._count_correct(count, build, expected_valid,
                                          items, rng, validator)

            rows.append({"case": kind, "n": count, "correct": correct,
                         "accuracy": round(correct / count, 4)})
            self._say(f"{kind}: {correct}/{count} verdicts as expected")

        self._save("validator.csv", rows)

        return rows

    @staticmethod
    def _count_correct(count: int, build: Callable[[Item], str], expected_valid: bool,
                       items: Sequence[Item], rng: random.Random,
                       validator: OfferValidator) -> int:
        correct = 0

        for _ in range(count):
            item = items[rng.randrange(C.N_ITEMS)]
            verdict = validator.is_valid(build(item), item)
            correct += int(verdict == expected_valid)

        return correct

    @staticmethod
    def _wrong_price(item: Item) -> str:
        return compose_offer(item, price=round(item.price * 1.15 + 1.0, 2))

    @staticmethod
    def _banned_claim(item: Item) -> str:
        return (f"Guaranteed best price on item {item.id} at {item.price:.2f} "
                f"EUR, free delivery.")

    @staticmethod
    def _over_length(item: Item) -> str:
        return "x" * 260 + f" {item.price:.2f}"


def build_pipeline(condition: str, ranker: ContentRanker) -> ServingPipeline:
    if condition == BATCH:
        return BatchPipeline(ranker)

    if condition == STREAM_TEMPLATE:
        return Pipeline(ranker, TemplateGenerator())

    if condition in C.GENERATION:
        return Pipeline(ranker, StubGenerator.from_profile(C.GENERATION[condition]))

    raise ValueError(condition)


@dataclass(frozen=True)
class DriverStatus:
    elapsed_s: float
    duration_s: float
    sent: int
    completed: int


class DriverObserver:
    """Receives progress events of an open-loop run; the base class ignores them."""

    def on_tick(self, status: DriverStatus) -> None:
        """Called about every `PROGRESS_TICK_S` while requests are being sent."""

    def on_drain(self, sent: int, pending: int) -> None:
        """Arrivals have stopped; `pending` requests are still being served."""


class OpenLoopDriver:
    """Poisson arrivals that do not wait for responses.

    A closed loop would slow down with the system and hide queueing.
    """

    def __init__(self, pipeline: ServingPipeline, load: float,
                 observer: Optional[DriverObserver] = None):
        self._pipeline = pipeline
        self._load = load
        self._observer = observer or DriverObserver()

    async def run(self, duration_s: float, start_id: int) -> List[Request]:
        rng = random.Random(C.SEED + start_id)
        started = time.perf_counter()
        arrival = started
        next_tick = started + C.PROGRESS_TICK_S
        tasks: List[asyncio.Task] = []

        while True:
            arrival += rng.expovariate(self._load)

            if arrival >= started + duration_s:
                break

            await asyncio.sleep(max(0.0, arrival - time.perf_counter()))

            request = Request(id=start_id + len(tasks),
                              user=rng.randrange(C.N_USERS),
                              item=rng.randrange(C.N_ITEMS),
                              arrival=arrival)

            tasks.append(asyncio.create_task(self._pipeline.handle(request)))

            if time.perf_counter() >= next_tick:
                self._observer.on_tick(self._status(started, duration_s, tasks))

                next_tick += C.PROGRESS_TICK_S

        self._observer.on_drain(len(tasks), sum(not task.done() for task in tasks))

        return await self._collect(tasks)

    @staticmethod
    def _status(started: float, duration_s: float,
                tasks: List[asyncio.Task]) -> DriverStatus:
        return DriverStatus(elapsed_s=time.perf_counter() - started,
                            duration_s=duration_s,
                            sent=len(tasks),
                            completed=sum(task.done() for task in tasks))

    @staticmethod
    async def _collect(tasks: List[asyncio.Task]) -> List[Request]:
        if not tasks:
            return []

        done, pending = await asyncio.wait(tasks, timeout=C.MAX_PENDING_S)

        for task in pending:
            task.cancel()

        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

        return [task.result() for task in done
                if not task.cancelled() and task.exception() is None]


class MeasurementObserver(DriverObserver):
    def __init__(self, say: Callable[[str], None], label: str):
        self._say = say
        self._label = label
        self.sent = 0

    def on_tick(self, status: DriverStatus) -> None:
        self._say(f"{self._label}: {status.elapsed_s:.1f}/{status.duration_s:.1f} s, "
                  f"sent {status.sent}, completed {status.completed}, "
                  f"in flight {status.sent - status.completed}")

    def on_drain(self, sent: int, pending: int) -> None:
        self.sent = sent

        if pending:
            self._say(f"{self._label}: arrivals stopped, {pending} requests pending, "
                      f"waiting up to {C.MAX_PENDING_S:.0f} s")


@dataclass(frozen=True)
class TrialResult:
    requests: List[Request]
    sent: int


class LatencyExperiment(Experiment):
    name = "latency"
    RAW_FIELDS = ["condition", "load", "trial", "request_id", "latency_ms",
                  "age_s", "cache_hit", "accepted", "stage_ms"]

    def run(self) -> List[dict]:
        cells = [(condition, load) for condition in CONDITIONS for load in C.LOADS]
        total_trials = len(cells) * C.TRIALS
        shortest = total_trials * (C.WARMUP_S + C.MEASURE_S)
        eta = EtaEstimator(total_trials)
        summary_rows: List[dict] = []
        raw_path = os.path.join(C.RESULTS, "latency_raw.csv")

        self._say(f"plan: {len(cells)} cells x {C.TRIALS} trials = {total_trials} "
                  f"trials, at least {format_duration(shortest)} in total")
        self._say("generating the workload and fitting the ranker")

        ranker = ContentRanker.fit(Workload())

        with open(raw_path, "w", newline="", encoding="utf-8") as handle:
            raw_writer = csv.DictWriter(handle, fieldnames=self.RAW_FIELDS)

            raw_writer.writeheader()

            for index, (condition, load) in enumerate(cells, start=1):
                self._say(f"cell {index}/{len(cells)}: {condition} at {load} events/s")

                requests = self._run_cell(condition, load, ranker, raw_writer, eta)

                summary_rows.append(self._summarise(condition, load, requests))
                self._say(self._describe_cell(summary_rows[-1]))

        self._say(f"wrote {raw_path}")
        self._save("latency_summary.csv", summary_rows)

        return summary_rows

    def _run_cell(self, condition: str, load: int, ranker: ContentRanker,
                  raw_writer: csv.DictWriter, eta: EtaEstimator) -> List[Request]:
        pooled: List[Request] = []

        for trial in range(C.TRIALS):
            label = f"{condition} @{load}/s trial {trial + 1}/{C.TRIALS}"
            result = asyncio.run(self._run_trial(condition, load, ranker, trial, label))

            raw_writer.writerows(self._raw_row(condition, load, trial, r)
                                 for r in result.requests)
            pooled.extend(result.requests)
            eta.complete_step()
            self._say(f"{label}: {self._describe_trial(result)} "
                      f"[{eta.describe('trials')}]")

        return pooled

    async def _run_trial(self, condition: str, load: int, ranker: ContentRanker,
                         trial: int, label: str) -> TrialResult:
        pipeline = build_pipeline(condition, ranker)
        observer = MeasurementObserver(self._say, label)

        # The warm-up fills the candidate cache and feature store; it is discarded.
        self._say(f"{label}: warm-up {C.WARMUP_S:.1f} s")
        await OpenLoopDriver(pipeline, load).run(
            C.WARMUP_S, start_id=C.WARMUP_REQUEST_ID_BASE)

        self._say(f"{label}: measuring {C.MEASURE_S:.1f} s")

        requests = await OpenLoopDriver(pipeline, load, observer).run(
            C.MEASURE_S, start_id=trial * C.TRIAL_REQUEST_ID_STRIDE)

        return TrialResult(requests=requests, sent=observer.sent)

    @staticmethod
    def _describe_trial(result: TrialResult) -> str:
        completed = len(result.requests)
        cancelled = result.sent - completed
        text = f"{completed} of {result.sent} requests completed, {cancelled} cancelled"

        if not result.requests:
            return text

        latencies = [r.latency_ms for r in result.requests]

        return (f"{text}, p50 {percentile(latencies, 50):.1f} ms, "
                f"p99 {percentile(latencies, 99):.1f} ms")

    @staticmethod
    def _describe_cell(row: dict) -> str:
        text = (f"{row['condition']} @{row['load']}/s summary: n={row['n']}, "
                f"p50 {row['p50_ms']} ms, p95 {row['p95_ms']} ms, "
                f"p99 {row['p99_ms']} ms, throughput {row['throughput_ev_s']}/s, "
                f"age p50 {row['age_median_s']} s")

        if row["g_median"] != "":
            text += f", generative share {row['g_median']}"

        return text

    @staticmethod
    def _raw_row(condition: str, load: int, trial: int, request: Request) -> dict:
        return {
            "condition": condition,
            "load": load,
            "trial": trial,
            "request_id": request.id,
            "latency_ms": round(request.latency_ms, 4),
            "age_s": round(request.age_s, 4),
            "cache_hit": int(request.cache_hit),
            "accepted": int(request.accepted),
            "stage_ms": json.dumps({stage: round(ms, 4)
                                    for stage, ms in request.stage_ms.items()}),
        }

    @staticmethod
    def _summarise(condition: str, load: int, requests: List[Request]) -> dict:
        latencies = [r.latency_ms for r in requests]
        ages = [r.age_s for r in requests]
        generative_share = [r.stage_ms["generate"] / r.latency_ms
                            for r in requests
                            if "generate" in r.stage_ms and r.latency_ms > 0]

        return {
            "condition": condition,
            "load": load,
            "n": len(latencies),
            "p50_ms": round(percentile(latencies, 50), 3),
            "p95_ms": round(percentile(latencies, 95), 3),
            "p99_ms": round(percentile(latencies, 99), 3),
            "throughput_ev_s": round(len(latencies) / (C.TRIALS * C.MEASURE_S), 1),
            "age_median_s": round(percentile(ages, 50), 3),
            "g_median": (round(percentile(generative_share, 50), 3)
                         if generative_share else ""),
            "cache_hit_rate": round(np.mean([r.cache_hit for r in requests]), 3),
            "accepted_rate": round(np.mean([r.accepted for r in requests]), 3),
        }


def main() -> Dict[str, List[dict]]:
    log = ProgressLog()
    experiments = (DriftExperiment(log), FairnessExperiment(log),
                   ValidatorExperiment(log), LatencyExperiment(log))
    total = len(experiments)
    results: Dict[str, List[dict]] = {}

    log.info("suite", f"starting {total} experiments, results go to {C.RESULTS}")

    for position, experiment in enumerate(experiments, start=1):
        started = time.monotonic()

        log.info("suite", f"[{position}/{total}] {experiment.name}: started")

        results[experiment.name] = experiment.run()

        log.info("suite", f"[{position}/{total}] {experiment.name}: finished in "
                          f"{format_duration(time.monotonic() - started)}")

    path = os.path.join(C.RESULTS, "summary.json")

    with open(path, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, default=str)

    log.info("suite", f"wrote {path}; all experiments finished")

    return results


if __name__ == "__main__":
    main()
