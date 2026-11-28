"""Print the measurements behind the manuscript in a compact form."""
from __future__ import annotations

import csv
import json
import os
from collections import defaultdict
from statistics import mean, median

from sim import config as C
from sim import results_loader as R


def raw_rows():
    with open(os.path.join(C.RESULTS, "latency_raw.csv"), newline="",
              encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def main() -> None:
    rows = raw_rows()
    by = defaultdict(list)
    for r in rows:
        by[(r["condition"], int(r["load"]))].append(r)

    print("Latency (pooled; trial medians in brackets)")
    for cond in ("B", "RT-S", "RT-G", "RT-G+C", "RT-E"):
        for load in C.LOADS:
            rr = by[(cond, load)]
            lat = sorted(float(x["latency_ms"]) for x in rr)
            tmed = {}
            for x in rr:
                tmed.setdefault(int(x["trial"]), []).append(float(x["latency_ms"]))
            tm = [median(v) for v in tmed.values()]
            def p(q):
                k = min(len(lat) - 1, int(q * (len(lat) - 1)))
                return lat[k]
            print(f"  {cond:6s} {load:3d}: n={len(lat):5d} "
                  f"p50={p(.50):8.2f} p95={p(.95):9.2f} p99={p(.99):9.2f} "
                  f"trial-p50={min(tm):7.2f}-{max(tm):7.2f}")

    print("\nStage medians at 100 events/s (ms)")
    for cond in ("B", "RT-S", "RT-G", "RT-G+C", "RT-E"):
        stages = sorted({k for r in by[(cond, 100)]
                         for k in json.loads(r["stage_ms"])})
        vals = {s: R.stage_median(cond, 100, s) for s in stages}
        print(f"  {cond:6s}: " + "  ".join(f"{k}={v:.1f}" for k, v in vals.items()))

    print("\nDrift")
    drift = R.drift_stats()
    for i in range(3):
        print(f"  pre={drift['pre'][i]:.4f} post={drift['post'][i]:.4f} "
              f"final={drift['final'][i]:.4f} recovery={drift['recovery'][i]}")
    print(f"  median pre={drift['pre_median']:.4f} post={drift['post_median']:.4f} "
          f"final={drift['final_median']:.4f} degradation={drift['degradation_median']:.4f}")

    print("\nFairness")
    for lam in (0.1, 0.2):
        st = R.fairness_stats(lam)
        print(f"  lambda={lam}: gini={st['gini_plain']:.4f}->{st['gini_alloc']:.4f} "
              f"ndcg={st['ndcg_plain']:.4f}->{st['ndcg_alloc']:.4f} "
              f"delta={st['delta']:+.4f}")

    print("\nValidator")
    for r in R.validator_rows():
        print(" ", r)


if __name__ == "__main__":
    main()
