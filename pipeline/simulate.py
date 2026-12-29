"""Seeded discrete-time simulation of a catalog ML pipeline.

The question Netflix asked of its own platform: of the wall-clock time
between an episode being delivered and results landing, how much is
compute and how much is waiting? This module models that split for two
platform designs over the same workload, using a simulated clock
(durations are modelled, not slept through), so a "nine hour" pipeline
runs in milliseconds of real time.

Workload: a season of episodes delivered in overlapping requests.
Marketing, localization, and artwork teams each ask for overlapping
subsets of the same season, and some requests repeat after a redelivery.
Each episode needs six models (shot detection, embeddings, artwork
candidates, clip selection, tagging, synopsis) plus two shared building
blocks (shot detection and embeddings feed several downstream models).

Old design (chained jobs):
  - every model is its own job in a dependency chain
  - each job waits to be scheduled, then the video is moved to it
  - shared building blocks are recomputed inside each pipeline that
    needs them
  - repeated requests redo finished work; overlapping season requests
    each run their full episode list

New design (the CPD Suite ideas, shrunk):
  - models run together in a few batched steps that stream frames
    through decode, preprocess, and inference, so compute itself is
    faster and there are far fewer scheduling waits and transfers
  - a run cache keyed on (flow, asset, code version) is checked in a
    cheap CPU step first; a hit never requests a GPU
  - shared building blocks are computed once and reused
  - overlapping season requests are coalesced: one run in flight, one
    waiting, and a waiting request is replaced only by one covering
    more episodes
"""

from __future__ import annotations

import random
import statistics
from dataclasses import dataclass, field

MODELS = ["shot_detection", "embeddings", "artwork", "clips", "tagging", "synopsis"]
SHARED_BLOCKS = ["shot_detection", "embeddings"]
# Mean compute minutes per model for a 45-60 minute episode (modelled).
MODEL_COMPUTE_MIN = {
    "shot_detection": 18.0,
    "embeddings": 22.0,
    "artwork": 34.0,
    "clips": 27.0,
    "tagging": 20.0,
    "synopsis": 20.0,
}
# How many downstream pipelines recompute each shared block in the old design.
SHARED_RECOMPUTES = {"shot_detection": 3, "embeddings": 3}

CODE_VERSION = "v1"


@dataclass
class Request:
    request_id: int
    flow: str
    episode_ids: list[int]
    arrival_min: float


@dataclass
class RunResult:
    request_id: int
    turnaround_min: float
    compute_min: float
    waiting_min: float
    episodes_computed: int
    cache_hits: int = 0
    coalesced_away: bool = False


@dataclass
class DesignResult:
    design: str
    runs: list[RunResult] = field(default_factory=list)

    @property
    def median_turnaround(self) -> float:
        active = [r.turnaround_min for r in self.runs if r.episodes_computed > 0]
        return statistics.median(active or [r.turnaround_min for r in self.runs])

    @property
    def p95_turnaround(self) -> float:
        vals = sorted(r.turnaround_min for r in self.runs)
        return vals[min(len(vals) - 1, int(0.95 * len(vals)))]

    @property
    def median_compute(self) -> float:
        active = [r.compute_min for r in self.runs if r.episodes_computed > 0]
        return statistics.median(active or [r.compute_min for r in self.runs])

    @property
    def compute_share(self) -> float:
        total_wall = sum(r.turnaround_min for r in self.runs)
        total_compute = sum(r.compute_min for r in self.runs)
        return total_compute / total_wall if total_wall else 0.0

    @property
    def total_episodes_computed(self) -> int:
        return sum(r.episodes_computed for r in self.runs)

    @property
    def total_cache_hits(self) -> int:
        return sum(r.cache_hits for r in self.runs)


def make_workload(seed: int = 7, seasons: int = 40, episodes_per_season: int = 8) -> list[Request]:
    """Overlapping season requests: each season is asked for several
    times with overlapping episode subsets, plus redelivery repeats."""
    rng = random.Random(seed)
    requests: list[Request] = []
    rid = 0
    clock = 0.0
    for season in range(seasons):
        base = season * episodes_per_season
        all_eps = list(range(base, base + episodes_per_season))
        # Four deliveries of overlapping subsets of the same season.
        subsets = [
            all_eps[:5],
            all_eps[3:],
            all_eps[:],
            all_eps[2:6],
        ]
        for subset in subsets:
            clock += rng.uniform(5, 40)
            requests.append(Request(rid, "catalog_ml", list(subset), clock))
            rid += 1
        # One exact redelivery repeat of the full-season request.
        clock += rng.uniform(5, 40)
        requests.append(Request(rid, "catalog_ml", list(all_eps), clock))
        rid += 1
    return requests


def _jitter(rng: random.Random, mean: float, cv: float = 0.25) -> float:
    return max(0.1, rng.gauss(mean, mean * cv))


def _episode_compute(rng: random.Random, batched: bool) -> float:
    """Compute minutes for one episode. Batched streaming steps share
    decode/preprocess across models, so compute itself gets faster."""
    total = sum(_jitter(rng, MODEL_COMPUTE_MIN[m]) for m in MODELS)
    if batched:
        total *= 0.40  # shared decode/preprocess + streaming, modelled
    return total


def run_old_design(requests: list[Request], seed: int = 11) -> DesignResult:
    rng = random.Random(seed)
    result = DesignResult("old_chained_jobs")
    for req in requests:
        compute = 0.0
        waiting = 0.0
        for _ep in req.episode_ids:
            # Each model is its own job: scheduling wait + video transfer
            # before any compute happens, in a dependency chain.
            for model in MODELS:
                waiting += _jitter(rng, 20.0)   # scheduling queue wait
                waiting += _jitter(rng, 13.0)    # moving video to the job
                compute += _jitter(rng, MODEL_COMPUTE_MIN[model])
            # Shared blocks recomputed by each downstream pipeline.
            for block in SHARED_BLOCKS:
                for _ in range(SHARED_RECOMPUTES[block] - 1):
                    waiting += _jitter(rng, 20.0)
                    waiting += _jitter(rng, 13.0)
                    compute += _jitter(rng, MODEL_COMPUTE_MIN[block])
        # Episodes in one request fan out with limited parallelism:
        # wall-clock is the chain for the slowest lane, modelled as
        # total work spread over 2 lanes plus the serial chain depth.
        lanes = max(1, len(req.episode_ids))
        wall = (compute + waiting) / lanes
        result.runs.append(
            RunResult(req.request_id, wall, compute / lanes, waiting / lanes,
                      episodes_computed=len(req.episode_ids))
        )
    return result


def run_new_design(requests: list[Request], seed: int = 11) -> DesignResult:
    rng = random.Random(seed)
    result = DesignResult("new_batched_cache_coalesced")
    cache: set[tuple[str, int, str]] = set()
    # Coalescing: group requests arriving close together for the same
    # flow; a later request that covers a superset replaces the waiting
    # one, and covered requests close as coalesced with the covering
    # run's turnaround.
    pending: list[Request] = []
    for req in requests:
        pending.append(req)
    coalesced_into: dict[int, int] = {}
    effective: list[Request] = []
    for req in pending:
        covered_by = None
        for other in effective:
            if (other.flow == req.flow
                    and set(req.episode_ids) <= set(other.episode_ids)
                    and req.arrival_min - other.arrival_min < 240):
                covered_by = other
                break
        if covered_by is not None:
            coalesced_into[req.request_id] = covered_by.request_id
        else:
            effective.append(req)

    turnaround_by_id: dict[int, RunResult] = {}
    for req in effective:
        compute = 0.0
        waiting = 0.0
        hits = 0
        computed = 0
        for ep in req.episode_ids:
            key = (req.flow, ep, CODE_VERSION)
            waiting += _jitter(rng, 0.4)  # cheap CPU cache check
            if key in cache:
                hits += 1
                continue
            cache.add(key)
            computed += 1
            # A few batched steps instead of a job chain: one scheduling
            # wait and one transfer per episode, shared blocks once.
            waiting += _jitter(rng, 6.0)
            waiting += _jitter(rng, 4.0)
            compute += _episode_compute(rng, batched=True)
        lanes = max(1, len(req.episode_ids))
        wall = (compute + waiting) / lanes + 2.0  # gateway + ack overhead
        rr = RunResult(req.request_id, wall, compute / lanes, waiting / lanes,
                       episodes_computed=computed, cache_hits=hits)
        turnaround_by_id[req.request_id] = rr
        result.runs.append(rr)

    for req_id, cover_id in coalesced_into.items():
        cover = turnaround_by_id[cover_id]
        result.runs.append(
            RunResult(req_id, cover.turnaround_min, 0.0, cover.turnaround_min,
                      episodes_computed=0, coalesced_away=True)
        )
    result.runs.sort(key=lambda r: r.request_id)
    return result


def run_new_design_no_cache_no_coalesce(requests: list[Request], seed: int = 11) -> DesignResult:
    """Ablation: batched steps only, no run cache, no coalescing."""
    rng = random.Random(seed)
    result = DesignResult("batched_only")
    for req in requests:
        compute = 0.0
        waiting = 0.0
        for _ep in req.episode_ids:
            waiting += _jitter(rng, 6.0)
            waiting += _jitter(rng, 4.0)
            compute += _episode_compute(rng, batched=True)
        lanes = max(1, len(req.episode_ids))
        wall = (compute + waiting) / lanes + 2.0
        result.runs.append(
            RunResult(req.request_id, wall, compute / lanes, waiting / lanes,
                      episodes_computed=len(req.episode_ids))
        )
    return result


def summarize(seeds: range = range(20)) -> dict:
    old_medians, new_medians, batch_medians = [], [], []
    old_shares, speedups, compute_speedups = [], [], []
    old_eps, new_eps, cache_hits = [], [], []
    for seed in seeds:
        requests = make_workload(seed=100 + seed)
        old = run_old_design(requests, seed=200 + seed)
        new = run_new_design(requests, seed=200 + seed)
        batch = run_new_design_no_cache_no_coalesce(requests, seed=200 + seed)
        old_medians.append(old.median_turnaround)
        new_medians.append(new.median_turnaround)
        batch_medians.append(batch.median_turnaround)
        old_shares.append(old.compute_share)
        speedups.append(old.median_turnaround / new.median_turnaround)
        compute_speedups.append(old.median_compute / max(new.median_compute, 0.01))
        old_eps.append(old.total_episodes_computed)
        new_eps.append(new.total_episodes_computed)
        cache_hits.append(new.total_cache_hits)
    return {
        "seeds": len(list(seeds)),
        "old_median_turnaround_min": round(statistics.median(old_medians), 1),
        "batched_only_median_turnaround_min": round(statistics.median(batch_medians), 1),
        "new_median_turnaround_min": round(statistics.median(new_medians), 1),
        "old_compute_share": round(statistics.median(old_shares), 3),
        "end_to_end_speedup": round(statistics.median(speedups), 2),
        "compute_speedup": round(statistics.median(compute_speedups), 2),
        "episodes_computed_old": int(statistics.median(old_eps)),
        "episodes_computed_new": int(statistics.median(new_eps)),
        "cache_hits_new": int(statistics.median(cache_hits)),
    }
