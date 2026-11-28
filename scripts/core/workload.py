"""Synthetic retail workload with a controlled preference shift."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from . import config as C


@dataclass(frozen=True)
class Item:
    id: int
    category: int
    provider: int
    price: float
    popularity: float


@dataclass(frozen=True)
class Session:
    user: int
    items: Tuple[int, ...]
    target: int
    category: int
    pre_drift: bool
    index: int


class Catalog:
    """Items with one category and one provider each and a Zipf-like popularity."""

    def __init__(self, rng: np.random.Generator):
        self.items = self._generate_items(rng)
        self.category = np.array([item.category for item in self.items])
        self.provider = np.array([item.provider for item in self.items])
        self.price = np.array([item.price for item in self.items])
        self.popularity = np.array([item.popularity for item in self.items])
        self.category_onehot = np.eye(C.N_CATEGORIES)[self.category]
        self.normalised_popularity = (
            self.popularity / self.popularity.max()).astype(np.float64)
        self._items_by_category = [
            np.flatnonzero(self.category == c) for c in range(C.N_CATEGORIES)]
        self._weights_by_category = [
            self.popularity[ids] / self.popularity[ids].sum()
            for ids in self._items_by_category]

    @staticmethod
    def _generate_items(rng: np.random.Generator) -> List[Item]:
        categories = np.arange(C.N_ITEMS) % C.N_CATEGORIES
        providers = np.arange(C.N_ITEMS) % C.N_PROVIDERS
        # Popularity is independent of category and provider.
        popularity = 1.0 / np.arange(1, C.N_ITEMS + 1) ** C.ZIPF_EXPONENT

        rng.shuffle(popularity)

        price = np.exp(rng.normal(C.PRICE_LOG_MEAN, C.PRICE_LOG_SIGMA,
                                  C.N_ITEMS)).round(2)

        return [Item(i, int(categories[i]), int(providers[i]), float(price[i]),
                     float(popularity[i]))
                for i in range(C.N_ITEMS)]

    def sample_items(self, rng: np.random.Generator, category: int,
                     size: int) -> Tuple[int, ...]:
        chosen = rng.choice(self._items_by_category[category], size=size,
                            replace=False, p=self._weights_by_category[category])

        return tuple(int(item) for item in chosen)


class UserPreferences:
    """Categorical preference of every user before and after the drift."""

    def __init__(self, rng: np.random.Generator):
        concentration = np.full(C.N_CATEGORIES, C.PREFERENCE_CONCENTRATION)
        before = rng.dirichlet(concentration, size=C.N_USERS)
        # Sharpen so that a few categories dominate and a shift is visible.
        before = np.power(before, C.PREFERENCE_SHARPENING)
        before /= before.sum(axis=1, keepdims=True)

        after = before.copy()
        n_drifting = int(round(C.DRIFT_FRACTION * C.N_USERS))
        drifting = rng.choice(C.N_USERS, size=n_drifting, replace=False)
        after[drifting] = np.roll(before[drifting], C.DRIFT_SHIFT, axis=1)
        self.before_drift = before
        self.after_drift = after

    def distribution(self, user: int, pre_drift: bool) -> np.ndarray:
        table = self.before_drift if pre_drift else self.after_drift

        return table[user]


class SessionGenerator:
    """Draws sessions from the user's current preferred category."""

    PHASES = ((True, C.SESSIONS_PER_USER_PRE), (False, C.SESSIONS_PER_USER_POST))

    def __init__(self, rng: np.random.Generator, catalog: Catalog,
                 preferences: UserPreferences):
        self._rng = rng
        self._catalog = catalog
        self._preferences = preferences

    def generate(self) -> List[Session]:
        sessions: List[Session] = []

        for user in range(C.N_USERS):
            for pre_drift, count in self.PHASES:
                for _ in range(count):
                    sessions.append(
                        self._session(user, pre_drift, index=len(sessions)))

        return sessions

    def _session(self, user: int, pre_drift: bool, index: int) -> Session:
        category = self._draw_category(user, pre_drift)
        length = int(self._rng.integers(C.SESSION_LEN_MIN, C.SESSION_LEN_MAX + 1))
        items = self._catalog.sample_items(self._rng, category, length)

        return Session(user=user, items=items, target=items[-1],
                       category=category, pre_drift=pre_drift, index=index)

    def _draw_category(self, user: int, pre_drift: bool) -> int:
        if self._rng.random() < C.NOISE_RATE:
            return int(self._rng.integers(C.N_CATEGORIES))

        preference = self._preferences.distribution(user, pre_drift)

        return int(self._rng.choice(C.N_CATEGORIES, p=preference))


@dataclass(frozen=True)
class DataSplit:
    """Training, evaluation and streaming sets derived from the sessions."""

    pre_train: List[Session]
    pre_eval: List[Session]
    post_eval: List[Session]
    stream: List[Session]

    @classmethod
    def from_sessions(cls, sessions: List[Session],
                      rng: np.random.Generator) -> "DataSplit":
        pre = [s for s in sessions if s.pre_drift]
        post = [s for s in sessions if not s.pre_drift]

        # Shuffle first so that every user appears in both pre-drift sets.
        rng.shuffle(pre)

        cut = int(C.TRAIN_FRACTION * len(pre))
        pre_train, pre_pool = pre[:cut], pre[cut:]

        rng.shuffle(pre_pool)

        pre_eval = pre_pool[:C.EVAL_SESSIONS]

        by_user: Dict[int, List[Session]] = {}

        for session in post:
            by_user.setdefault(session.user, []).append(session)

        post_eval = [by_user[u][0] for u in range(C.N_USERS)][:C.EVAL_SESSIONS]
        remaining = [by_user[u][1:] for u in range(C.N_USERS)]

        return cls(pre_train, pre_eval, post_eval, cls._interleave(remaining))

    @staticmethod
    def _interleave(per_user: List[List[Session]]) -> List[Session]:
        """Round-robin over users, so every user is updated at a similar rate.

        A property of the simulator, not of a production trace.
        """

        stream: List[Session] = []

        for position in range(max(len(sessions) for sessions in per_user)):
            for sessions in per_user:
                if position < len(sessions):
                    stream.append(sessions[position])

        return stream


class Workload:
    """Catalog, user preferences, sessions and the derived data split."""

    def __init__(self, seed: int = C.SEED):
        rng = np.random.default_rng(seed)
        self.catalog = Catalog(rng)
        self.preferences = UserPreferences(rng)
        self.sessions = SessionGenerator(rng, self.catalog, self.preferences).generate()
        self.split = DataSplit.from_sessions(self.sessions, rng)
