"""Asyncio serving path: stages, offer generation, validation, allocation, pipelines.

Every stage is a coroutine behind a bounded worker pool. The offer stage is
pluggable: the stubs model the service time of a hosted, cached or edge LLM
and return a deterministic text, so a real model can replace them behind
`OfferGenerator` without touching the rest of the path.
"""

from __future__ import annotations

import asyncio
import math
import random
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from . import config as C
from .ranker import ContentRanker
from .workload import Catalog, Item, Session

GENERATE_STAGE = "generate"


@dataclass
class Request:
    id: int
    user: int
    item: int
    arrival: float
    stage_ms: Dict[str, float] = field(default_factory=dict)
    service_ms: Dict[str, float] = field(default_factory=dict)
    latency_ms: float = 0.0
    age_s: float = 0.0
    response: str = ""
    accepted: bool = True
    cache_hit: bool = False
    provider: int = 0
    price: float = 0.0


class ServiceTime(ABC):
    @abstractmethod
    def sample(self) -> float:
        """Draw one service time, in seconds."""


class JitteredServiceTime(ServiceTime):
    def __init__(self, base_ms: float, rng: random.Random):
        self._base_s = base_ms / 1000.0
        self._rng = rng

    def sample(self) -> float:
        return self._base_s * self._rng.uniform(*C.SERVICE_JITTER)


class FixedServiceTime(ServiceTime):
    def __init__(self, seconds: float):
        self._seconds = seconds

    def sample(self) -> float:
        return self._seconds


class LogNormalServiceTime(ServiceTime):
    """Log-normal delay calibrated to a median and a 99th percentile."""

    def __init__(self, median_ms: float, p99_ms: float, rng: random.Random):
        self._median_s = median_ms / 1000.0
        self._sigma = (math.log(p99_ms) - math.log(median_ms)) / C.LOGNORMAL_P99_Z
        self._rng = rng

    def sample(self) -> float:
        delay = math.exp(self._rng.normalvariate(math.log(self._median_s),
                                                 self._sigma))
        low, high = C.GENERATION_DELAY_BOUNDS

        return min(max(delay, low * self._median_s), high * self._median_s)


class WorkerPool:
    """Bounded pool that records queueing and service time on the request."""

    def __init__(self, workers: int):
        self._slots = asyncio.Semaphore(workers)

    async def serve(self, request: Request, stage: str,
                    service_time: ServiceTime) -> None:
        queued_at = time.perf_counter()

        async with self._slots:
            started_at = time.perf_counter()

            await asyncio.sleep(service_time.sample())

            finished_at = time.perf_counter()

        request.stage_ms[stage] = (finished_at - queued_at) * 1000.0
        request.service_ms[stage] = (finished_at - started_at) * 1000.0


class Stage:
    def __init__(self, name: str, base_ms: float, workers: int):
        self.name = name
        self._pool = WorkerPool(workers)
        rng = random.Random(C.SEED + sum(ord(c) for c in name))
        self._service_time = JitteredServiceTime(base_ms, rng)

    async def run(self, request: Request) -> None:
        await self._pool.serve(request, self.name, self._service_time)


def compose_offer(item: Item, price: Optional[float] = None) -> str:
    shown_price = item.price if price is None else price

    return (f"Because you have been browsing category {item.category} "
            f"items, we suggest item {item.id} from provider "
            f"{item.provider} at {shown_price:.2f} EUR.")


class OfferGenerator(ABC):
    def __init__(self, workers: int, service_time: ServiceTime):
        self._pool = WorkerPool(workers)
        self._service_time = service_time

    async def generate(self, request: Request, item: Item) -> str:
        await self._pool.serve(request, GENERATE_STAGE, self._service_time)

        return self.compose(item)

    @abstractmethod
    def compose(self, item: Item) -> str:
        ...


class StubGenerator(OfferGenerator):
    """Stand-in for a hosted, cached or edge LLM: modelled delay, fixed text."""

    def __init__(self, median_ms: float, p99_ms: float, workers: int):
        rng = random.Random(C.SEED + int(median_ms))

        super().__init__(workers, LogNormalServiceTime(median_ms, p99_ms, rng))

    @classmethod
    def from_profile(cls, profile: C.GenerationProfile) -> "StubGenerator":
        return cls(profile.median_ms, profile.p99_ms, profile.workers)

    def compose(self, item: Item) -> str:
        return compose_offer(item)


class TemplateGenerator(OfferGenerator):
    def __init__(self):
        super().__init__(C.TEMPLATE_WORKERS, FixedServiceTime(C.TEMPLATE_SERVICE_S))

    def compose(self, item: Item) -> str:
        return (f"Category {item.category} item {item.id} from provider "
                f"{item.provider}: {item.price:.2f} EUR.")


class OfferValidator:
    """Mechanical checks that a generated offer can be shown to a user."""

    def __init__(self, max_length: int = C.MAX_OFFER_LENGTH,
                 banned_claims: Sequence[str] = C.BANNED_CLAIMS):
        self._max_length = max_length
        self._banned_claims = banned_claims

    def is_valid(self, text: str, item: Item) -> bool:
        if len(text) > self._max_length:
            return False

        if f"{item.price:.2f}" not in text:
            return False

        lowered = text.lower()

        return not any(claim in lowered for claim in self._banned_claims)


class ProviderCapAllocator:
    """Greedy top-k list with at most `cap` items per provider (soft)."""

    def __init__(self, providers: np.ndarray, cap: int = C.PROVIDER_CAP,
                 k: int = C.TOP_K):
        self._providers = providers
        self._cap = cap
        self._k = k

    def allocate(self, ranked: Sequence[int]) -> List[int]:
        chosen: List[int] = []
        deferred: List[int] = []
        per_provider: Dict[int, int] = {}

        for item in ranked:
            provider = int(self._providers[item])

            if per_provider.get(provider, 0) < self._cap:
                chosen.append(int(item))

                per_provider[provider] = per_provider.get(provider, 0) + 1
            else:
                deferred.append(int(item))

            if len(chosen) >= self._k:
                break

        for item in deferred:
            if len(chosen) >= self._k:
                break

            chosen.append(int(item))

        return chosen


class BalancedExposureAllocator:
    """Re-ranks with a penalty on providers that already received much exposure.

    Exposure accumulates across calls, so the allocator balances the whole
    cohort of users and not each list in isolation.
    """

    def __init__(self, providers: np.ndarray, penalty: float, target: float,
                 k: int = C.TOP_K):
        self._providers = providers
        self._penalty = penalty
        self._target = target
        self._k = k
        self.exposure = np.zeros(int(providers.max()) + 1, dtype=float)

    def allocate(self, candidates: Sequence[int], scores: np.ndarray) -> List[int]:
        chosen: List[int] = []
        used: Set[int] = set()

        for _ in range(self._k):
            best = self._best_candidate(candidates, scores, used)

            if best is None:
                break

            chosen.append(best)
            used.add(best)

            self.exposure[int(self._providers[best])] += 1

        return chosen

    def _best_candidate(self, candidates: Sequence[int], scores: np.ndarray,
                        used: Set[int]) -> Optional[int]:
        best, best_utility = None, -1e18

        for item in candidates:
            if item in used:
                continue

            provider = int(self._providers[item])
            load = float(self.exposure[provider]) / max(self._target, 1e-9)
            utility = float(scores[item]) - self._penalty * load

            if utility > best_utility:
                best, best_utility = int(item), utility

        return best


class FeatureStore:
    """Time of the last observed event per user; defines recommendation age."""

    def __init__(self):
        self._last_event: Dict[int, float] = {}

    def touch(self, user: int) -> None:
        self._last_event[user] = time.perf_counter()

    def age_s(self, user: int, default_event_time: float) -> float:
        last = self._last_event.get(user, default_event_time)

        return max(0.0, time.perf_counter() - last)


class RetrievalIndex:
    """Cosine search over item vectors; user vectors drift towards viewed items."""

    def __init__(self, catalog: Catalog):
        rng = np.random.default_rng(C.SEED + C.RETRIEVAL_SEED_OFFSET)
        features = np.hstack([
            catalog.category_onehot,
            np.eye(C.N_PROVIDERS)[catalog.provider],
            np.log1p(catalog.price)[:, None],
        ])
        projection = rng.normal(size=(features.shape[1], C.EMBED_DIM))
        self._item_vectors = self._normalise(features @ projection)
        self._user_vectors = self._normalise(rng.normal(size=(C.N_USERS, C.EMBED_DIM)))

    @staticmethod
    def _normalise(vectors: np.ndarray) -> np.ndarray:
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def search(self, user: int, k: int = C.CANDIDATE_POOL) -> List[int]:
        similarity = self._item_vectors @ self._user_vectors[user]

        return [int(item) for item in np.argsort(-similarity)[:k]]

    def observe(self, user: int, item: int) -> None:
        current = self._user_vectors[user]
        updated = current + C.RETRIEVAL_LEARNING_RATE * (self._item_vectors[item] - current)
        self._user_vectors[user] = updated / np.linalg.norm(updated)


class CandidateCache:
    def __init__(self, ttl_s: float = C.CANDIDATE_CACHE_TTL_S):
        self._ttl_s = ttl_s
        self._entries: Dict[int, Tuple[float, List[int]]] = {}

    def get(self, user: int, now: float) -> Optional[List[int]]:
        entry = self._entries.get(user)

        if entry is not None and now - entry[0] < self._ttl_s:
            return entry[1]

        return None

    def put(self, user: int, now: float, candidates: List[int]) -> None:
        self._entries[user] = (now, candidates)


class ServingPipeline(ABC):
    @abstractmethod
    async def handle(self, request: Request) -> Request:
        ...


class Pipeline(ServingPipeline):
    """Event-driven path: ingest, process, features, retrieve, rank, offer, allocate."""

    def __init__(self, ranker: ContentRanker, generator: Optional[OfferGenerator],
                 online: bool = False):
        self._ranker = ranker
        self._catalog = ranker.catalog
        self._generator = generator
        self._online = online
        self._stages = {name: Stage(name, C.STAGE_MS[name], C.STAGE_WORKERS[name])
                        for name in C.STAGE_MS}
        self._features = FeatureStore()
        self._index = RetrievalIndex(self._catalog)
        self._cache = CandidateCache()
        self._validator = OfferValidator()
        self._allocator = ProviderCapAllocator(self._catalog.provider)

    async def handle(self, request: Request) -> Request:
        try:
            await self._stages["ingest"].run(request)
            await self._stages["process"].run(request)
            self._observe_event(request)
            await self._stages["feature"].run(request)

            candidates = await self._retrieve(request)
            ranked = await self._rank(request, candidates)

            await self._compose_offer(request, ranked)

            await self._stages["allocate"].run(request)

            ranked = self._allocator.allocate(ranked)

            await self._stages["network"].run(request)
            self._finish(request, ranked)
        except asyncio.CancelledError:
            raise
        except Exception:
            # A failed request is recorded as rejected and must not abort the trial.
            request.latency_ms = (time.perf_counter() - request.arrival) * 1000.0
            request.accepted = False

        return request

    def _observe_event(self, request: Request) -> None:
        self._features.touch(request.user)
        self._index.observe(request.user, request.item)

        if self._online:
            self._ranker.update(self._session_of(request))

    def _session_of(self, request: Request) -> Session:
        return Session(user=request.user, items=(request.item,),
                       target=request.item,
                       category=int(self._catalog.category[request.item]),
                       pre_drift=False, index=-1)

    async def _retrieve(self, request: Request) -> List[int]:
        now = time.perf_counter()
        cached = self._cache.get(request.user, now)

        if cached is not None:
            request.cache_hit = True

            await self._serve_cache_hit(request)

            return cached

        await self._stages["retrieve"].run(request)

        candidates = self._index.search(request.user)

        self._cache.put(request.user, now, candidates)

        return candidates

    @staticmethod
    async def _serve_cache_hit(request: Request) -> None:
        # A hit skips the vector search but still costs a short lookup.
        started_at = time.perf_counter()

        await asyncio.sleep(C.CACHE_HIT_SERVICE_S)

        elapsed_ms = (time.perf_counter() - started_at) * 1000.0
        request.stage_ms["retrieve"] = elapsed_ms
        request.service_ms["retrieve"] = elapsed_ms

    async def _rank(self, request: Request, candidates: List[int]) -> List[int]:
        await self._stages["rank"].run(request)

        scores = self._ranker.scores(request.user)

        return sorted(candidates, key=lambda item: -scores[item])[:C.TOP_K]

    async def _compose_offer(self, request: Request, ranked: List[int]) -> None:
        if self._generator is None:
            request.response = f"top-10: {ranked}"

            return

        item = self._catalog.items[ranked[0]]
        request.response = await self._generator.generate(request, item)
        request.accepted = self._validator.is_valid(request.response, item)

    def _finish(self, request: Request, ranked: List[int]) -> None:
        request.provider = int(self._catalog.provider[ranked[0]])
        request.price = float(self._catalog.price[ranked[0]])
        request.latency_ms = (time.perf_counter() - request.arrival) * 1000.0
        request.age_s = self._features.age_s(request.user, request.arrival)

        self._features.touch(request.user)


class BatchPipeline(ServingPipeline):
    """Nightly batch baseline: serving is a dictionary lookup."""

    def __init__(self, ranker: ContentRanker):
        self._catalog = ranker.catalog
        self._snapshot_time = time.time() - C.BATCH_AGE_S
        self._recommendations = {user: ranker.recommend(user, k=C.TOP_K)
                                 for user in range(C.N_USERS)}
        self._lookup_slots = asyncio.Semaphore(C.BATCH_LOOKUP_WORKERS)

    async def handle(self, request: Request) -> Request:
        async with self._lookup_slots:
            await asyncio.sleep(C.BATCH_LOOKUP_S)

        await asyncio.sleep(C.BATCH_NETWORK_S)

        request.latency_ms = (time.perf_counter() - request.arrival) * 1000.0
        request.age_s = time.time() - self._snapshot_time
        recommended = self._recommendations[request.user]
        request.response = f"top-10: {recommended}"
        request.provider = int(self._catalog.provider[recommended[0]])
        request.price = float(self._catalog.price[recommended[0]])
        request.stage_ms["network"] = C.BATCH_NETWORK_REPORTED_MS
        request.service_ms["network"] = C.BATCH_NETWORK_REPORTED_MS

        return request
