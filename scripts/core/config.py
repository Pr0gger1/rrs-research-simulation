"""Parameters of the synthetic workload, the ranker and the serving experiment."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict

SEED = 20261024

# Workload
N_USERS = 2_000
N_ITEMS = 800
N_CATEGORIES = 20
N_PROVIDERS = 40
SESSIONS_PER_USER_PRE = 20
SESSIONS_PER_USER_POST = 10
SESSION_LEN_MIN = 4
SESSION_LEN_MAX = 8
NOISE_RATE = 0.10  # share of sessions drawn from a random category
ZIPF_EXPONENT = 1.15
PRICE_LOG_MEAN = 3.2
PRICE_LOG_SIGMA = 0.55
PREFERENCE_CONCENTRATION = 0.35  # Dirichlet prior over categories
PREFERENCE_SHARPENING = 1.6
TRAIN_FRACTION = 0.8  # share of pre-drift sessions used for training

# Preference drift
DRIFT_FRACTION = 0.60
DRIFT_SHIFT = 10  # category c -> (c + 10) % 20 for drifting users
DRIFT_SEEDS = (SEED, SEED + 1, SEED + 2)
RECOVERY_FRACTION = 0.95  # recovered = within 5 % of the pre-drift NDCG
PRE_DRIFT_PHASE = "pre-drift"
POST_DRIFT_PHASE = "post-drift"
# One post-drift session per user is held out for evaluation.
STREAM_SESSIONS = N_USERS * (SESSIONS_PER_USER_POST - 1)

# Ranking
EMBED_DIM = 32
POPULARITY_BETA = 0.35
PREFERENCE_SMOOTHING = 0.5  # pseudo-count added to every category
ONLINE_ALPHA = 0.25
EVAL_SESSIONS = 1_000
DRIFT_EVAL_EVERY = 50
TOP_K = 10
CANDIDATE_POOL = 100

# Serving
LOADS = (100, 200, 400)  # events per second
TRIALS = 5
WARMUP_S = 2.0
MEASURE_S = 8.0
MAX_PENDING_S = 5.0
WARMUP_REQUEST_ID_BASE = 1_000_000
TRIAL_REQUEST_ID_STRIDE = 100_000

# Console progress
PROGRESS_TICK_S = 2.0  # interval between status lines inside a measurement
DRIFT_LOG_EVERY = 1_000  # sessions between status lines of the drift replay

# Base service time (ms) and worker count of every non-generative stage.
STAGE_MS = {
    "ingest": 0.25,
    "process": 1.60,
    "feature": 0.90,
    "retrieve": 3.20,
    "rank": 2.10,
    "allocate": 1.10,
    "network": 0.90,
}
STAGE_WORKERS = {
    "ingest": 32,
    "process": 16,
    "feature": 32,
    "retrieve": 16,
    "rank": 16,
    "allocate": 8,
    "network": 16,
}
SERVICE_JITTER = (0.8, 1.2)  # uniform multiplier around the base service time

RETRIEVAL_SEED_OFFSET = 7
RETRIEVAL_LEARNING_RATE = 0.02
CANDIDATE_CACHE_TTL_S = 5.0
CACHE_HIT_SERVICE_S = 0.0004


@dataclass(frozen=True)
class GenerationProfile:
    """Log-normal service-time model of the offer stage, fixed by median and p99."""

    median_ms: float
    p99_ms: float
    workers: int


# Hosted LLM (RT-G), the same model with a cached prompt prefix (RT-G+C)
# and an edge deployment (RT-E).
GENERATION: Dict[str, GenerationProfile] = {
    "RT-G": GenerationProfile(median_ms=140.0, p99_ms=420.0, workers=24),
    "RT-G+C": GenerationProfile(median_ms=48.0, p99_ms=150.0, workers=24),
    "RT-E": GenerationProfile(median_ms=18.0, p99_ms=60.0, workers=12),
}
LOGNORMAL_P99_Z = 2.326  # standard-normal quantile of the 99th percentile
GENERATION_DELAY_BOUNDS = (0.4, 8.0)  # clamp, as multiples of the median

TEMPLATE_WORKERS = 64
TEMPLATE_SERVICE_S = 0.0004

# The precomputed list is six hours old at the start of the measurement
# window; this is a scenario parameter, not a measured property.
BATCH_AGE_S = 6.0 * 3600.0
BATCH_LOOKUP_WORKERS = 64
BATCH_LOOKUP_S = 0.0005
BATCH_NETWORK_S = 0.0009
BATCH_NETWORK_REPORTED_MS = 0.9

# Offer validation
MAX_OFFER_LENGTH = 240
BANNED_CLAIMS = ("guaranteed", "best price", "free", "risk-free")

# Exposure allocation
PROVIDER_CAP = 2  # max items from one provider in a top-10 list
FAIRNESS_LAMBDAS = (0.0, 0.05, 0.10, 0.20)

# Paths
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(ROOT, "figures")

os.makedirs(RESULTS, exist_ok=True)
os.makedirs(FIGURES, exist_ok=True)
