"""Linear content ranker and the preference-drift replay.

The item tower is fixed (category one-hot plus a popularity prior); the user
tower is a categorical preference vector. The batch model freezes it after
offline training, the streaming model updates it after every session.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence

import numpy as np

from . import config as C
from .metrics import find_recovery_step, hit, ndcg_gain, rank_of, reciprocal_rank
from .workload import Catalog, Session, Workload


@dataclass(frozen=True)
class RankingMetrics:
    ndcg: float
    recall: float
    mrr: float


class ContentRanker:
    def __init__(self, catalog: Catalog, preferences: np.ndarray):
        self.catalog = catalog
        self.preferences = preferences

    @classmethod
    def fit(cls, workload: Workload) -> "ContentRanker":
        counts = np.full((C.N_USERS, C.N_CATEGORIES), C.PREFERENCE_SMOOTHING,
                         dtype=np.float64)

        for session in workload.split.pre_train:
            counts[session.user, session.category] += 1.0

        preferences = counts / counts.sum(axis=1, keepdims=True)

        return cls(workload.catalog, preferences)

    def copy(self) -> "ContentRanker":
        return ContentRanker(self.catalog, self.preferences.copy())

    def scores(self, user: int) -> np.ndarray:
        return (self.preferences[user] @ self.catalog.category_onehot.T
                + C.POPULARITY_BETA * self.catalog.normalised_popularity)

    def recommend(self, user: int, k: int = C.TOP_K,
                  exclude: Iterable[int] = ()) -> List[int]:
        scores = self.scores(user)
        excluded = list(exclude)

        if excluded:
            scores[excluded] = -np.inf

        order = np.argsort(-scores, kind="stable")[:k]

        return [int(item) for item in order]

    def update(self, session: Session, alpha: float = C.ONLINE_ALPHA) -> None:
        observed = np.zeros(C.N_CATEGORIES)
        observed[session.category] = 1.0
        row = (1.0 - alpha) * self.preferences[session.user] + alpha * observed
        self.preferences[session.user] = row / row.sum()

    def evaluate(self, sessions: Sequence[Session],
                 k: int = C.TOP_K) -> RankingMetrics:
        ndcg, recall, mrr = [], [], []

        for session in sessions:
            recommended = self.recommend(session.user, k=k,
                                         exclude=session.items[:-1])
            rank = rank_of(recommended, session.target)

            ndcg.append(ndcg_gain(rank))
            recall.append(hit(rank))
            mrr.append(reciprocal_rank(rank))

        return RankingMetrics(ndcg=float(np.mean(ndcg)),
                              recall=float(np.mean(recall)),
                              mrr=float(np.mean(mrr)))


@dataclass(frozen=True)
class DriftPoint:
    step: int
    batch: float
    stream: float
    phase: str


@dataclass(frozen=True)
class DriftSummary:
    pre_ndcg: float
    post_batch_ndcg: float
    post_stream_ndcg: float
    batch_final_ndcg: float
    degradation_batch: float
    degradation_stream: float
    recovery_sessions: Optional[int]


class DriftObserver:
    """Receives progress events of a drift replay; the base class ignores them."""

    def on_baseline(self, pre_ndcg: float, post_ndcg: float) -> None:
        """The model is trained and evaluated before and right after the shift."""

    def on_point(self, point: DriftPoint) -> None:
        """The streaming model was evaluated after `point.step` sessions."""


class DriftReplay:
    """Replays the post-drift stream through a frozen and an updating model."""

    def __init__(self, workload: Workload, observer: Optional[DriftObserver] = None):
        self._workload = workload
        self._observer = observer or DriftObserver()

    def run(self) -> tuple[List[DriftPoint], DriftSummary]:
        split = self._workload.split
        batch = ContentRanker.fit(self._workload)
        streaming = batch.copy()

        pre = batch.evaluate(split.pre_eval).ndcg
        post = batch.evaluate(split.post_eval).ndcg
        points = [
            DriftPoint(0, pre, pre, C.PRE_DRIFT_PHASE),
            DriftPoint(1, post, post, C.POST_DRIFT_PHASE),
        ]

        self._observer.on_baseline(pre, post)

        # The batch model never changes, so its NDCG is evaluated once.
        for step, session in enumerate(split.stream, start=1):
            streaming.update(session)

            if step % C.DRIFT_EVAL_EVERY == 0:
                point = DriftPoint(step, post,
                                   streaming.evaluate(split.post_eval).ndcg,
                                   C.POST_DRIFT_PHASE)

                points.append(point)
                self._observer.on_point(point)

        return points, self._summarise(points, pre, post)

    @staticmethod
    def _summarise(points: List[DriftPoint], pre: float, post: float) -> DriftSummary:
        post_drift = [p for p in points if p.phase == C.POST_DRIFT_PHASE]
        recovery = find_recovery_step(((p.step, p.stream) for p in post_drift), pre)

        return DriftSummary(
            pre_ndcg=pre,
            post_batch_ndcg=post,
            post_stream_ndcg=points[-1].stream,
            batch_final_ndcg=points[-1].batch,
            degradation_batch=pre - post,
            degradation_stream=pre - min(p.stream for p in post_drift),
            recovery_sessions=recovery,
        )
