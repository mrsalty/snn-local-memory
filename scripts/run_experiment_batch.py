"""Parallel driver for M3 experiment 001 across root seeds.

Each root seed is an independent, self-seeded unit, so running seeds in parallel
gives bit-identical results to the serial run while using every available core.
This is a pure orchestration layer: it never imports or configures the simulator,
it only launches the existing ``python -m snn.experiment`` once per seed.

Usage:
    .venv/bin/python scripts/run_experiment_batch.py --count 20
    .venv/bin/python scripts/run_experiment_batch.py --start 100 --count 20 \
        --workers 8 --output outputs/experiment-001
    .venv/bin/python scripts/run_experiment_batch.py --start 100 --count 20 \
        --homeostatic-scaling --output outputs/experiment-002
"""

from __future__ import annotations

import argparse
import concurrent.futures
import subprocess
import sys
from pathlib import Path


def _run_seed(seed: int, output: Path, extra: list[str]) -> int:
    """Run one seed in a subprocess, returning its exit code."""

    output.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-m",
        "snn.experiment",
        "--seed",
        str(seed),
        "--output",
        str(output),
        *extra,
    ]
    with (output / f"seed-{seed}.log").open("w") as log:
        return subprocess.run(command, stdout=log, check=False).returncode


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M3 experiment 001 seeds in parallel.")
    parser.add_argument("--start", type=int, default=100, help="first root seed (inclusive)")
    parser.add_argument("--count", type=int, default=None, help="number of consecutive seeds")
    parser.add_argument("--output", type=Path, default=Path("outputs/experiment-001"))
    parser.add_argument("--workers", type=int, default=None, help="parallel worker processes")
    parser.add_argument("--dt-ms", type=float, default=None, help="override integration dt (ms)")
    parser.add_argument(
        "--homeostatic-scaling", action="store_true", help="add the homeostatic-scaled v2 arm"
    )
    parser.add_argument(
        "--ee-l1-target-mv", type=float, default=None, help="E->E L1 target per cell"
    )
    parser.add_argument(
        "--covariance-learning", action="store_true", help="add the covariance-learning v4 arms"
    )
    parser.add_argument("--eta-covariance-mv", type=float, default=None)
    parser.add_argument("--train-epochs", type=int, default=None)
    parser.add_argument("--retrieval-trials", type=int, default=None)
    args = parser.parse_args()

    if args.count is None:
        parser.error("--count is required")

    extra: list[str] = []
    if args.dt_ms is not None:
        extra += ["--dt-ms", str(args.dt_ms)]
    if args.homeostatic_scaling:
        extra += ["--homeostatic-scaling"]
        if args.ee_l1_target_mv is not None:
            extra += ["--ee-l1-target-mv", str(args.ee_l1_target_mv)]
    if args.covariance_learning:
        extra += ["--covariance-learning"]
        if args.eta_covariance_mv is not None:
            extra += ["--eta-covariance-mv", str(args.eta_covariance_mv)]
    if args.train_epochs is not None:
        extra += ["--train-epochs", str(args.train_epochs)]
    if args.retrieval_trials is not None:
        extra += ["--retrieval-trials", str(args.retrieval_trials)]

    seeds = list(range(args.start, args.start + args.count))
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_run_seed, seed, args.output, extra) for seed in seeds]
        for seed, future in zip(seeds, futures, strict=True):
            if future.result() != 0:
                print(
                    f"seed {seed} failed; see {args.output / f'seed-{seed}.log'}",
                    file=sys.stderr,
                )
                raise SystemExit(1)

    print(f"completed {len(seeds)} seeds -> {args.output}")


if __name__ == "__main__":
    main()
