#!/usr/bin/env python3
"""Run every decoder on one session and print a comparison table.

    python scripts/benchmark.py                 # baselines only, no torch needed
    python scripts/benchmark.py --models all    # add the GRU and transformer

The table is the point of the project: a neural network is only interesting
here if it beats a Kalman filter that takes two seconds to fit.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from neural_decoding.data import prepare, synthetic  # noqa: E402
from neural_decoding.metrics import evaluate  # noqa: E402
from neural_decoding.models.baselines import KalmanDecoder, WienerFilter  # noqa: E402

BASELINES = ("wiener", "kalman")
NETWORKS = ("gru", "attention")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", default="baselines",
                   help="'baselines', 'all', or a comma-separated list")
    p.add_argument("--trials", type=int, default=500)
    p.add_argument("--neurons", type=int, default=96)
    p.add_argument("--history-bins", type=int, default=8)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("results/benchmark.json"))
    p.add_argument("--quiet", action="store_true")
    return p.parse_args(argv)


def resolve_models(spec: str) -> list[str]:
    if spec == "baselines":
        return list(BASELINES)
    if spec == "all":
        return list(BASELINES) + list(NETWORKS)
    names = [s.strip() for s in spec.split(",") if s.strip()]
    unknown = set(names) - set(BASELINES) - set(NETWORKS)
    if unknown:
        raise SystemExit(f"unknown model(s): {sorted(unknown)}")
    return names


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    models = resolve_models(args.models)

    # --- data -----------------------------------------------------------
    cfg = synthetic.SyntheticConfig(
        n_trials=args.trials, n_neurons=args.neurons, seed=args.seed
    )
    session = synthetic.generate(cfg)
    print(session.summary())

    split = prepare.split_trials(len(session), seed=args.seed)
    print(f"  {split}\n")

    norm = prepare.Normaliser().fit(session.spikes[split.train])
    spikes = norm.transform(session.spikes)
    velocity = session.velocity

    results: dict[str, dict] = {}

    # --- Kalman: needs whole trials, so it is handled before windowing ---
    if "kalman" in models:
        t0 = time.perf_counter()
        kf = KalmanDecoder(lag_bins=max(args.history_bins // 2, 1))
        kf.fit(spikes[split.train], velocity[split.train])
        pred = kf.predict(spikes[split.test])
        elapsed = time.perf_counter() - t0

        scores = evaluate(
            velocity[split.test].reshape(-1, 2), pred.reshape(-1, 2)
        )
        results["kalman"] = {**scores.as_dict(), "fit_seconds": elapsed}
        print(f"kalman     {scores}  [{elapsed:.1f}s]")

    # --- windowed models -------------------------------------------------
    need_windows = [m for m in models if m != "kalman"]
    if need_windows:
        X, y = prepare.make_windows(spikes, velocity, history_bins=args.history_bins)
        n_bins = session.spikes.shape[1]

        def rows(trial_idx: np.ndarray) -> np.ndarray:
            return (trial_idx[:, None] * n_bins + np.arange(n_bins)).ravel()

        idx = {k: rows(getattr(split, k)) for k in ("train", "val", "test")}

    if "wiener" in models:
        t0 = time.perf_counter()
        wf = WienerFilter(alpha=1.0).fit(X[idx["train"]], y[idx["train"]])
        scores = evaluate(y[idx["test"]], wf.predict(X[idx["test"]]))
        elapsed = time.perf_counter() - t0
        results["wiener"] = {**scores.as_dict(), "fit_seconds": elapsed}
        print(f"wiener     {scores}  [{elapsed:.1f}s]")

    nets = [m for m in models if m in NETWORKS]
    if nets:
        from neural_decoding.models.recurrent import build_model
        from neural_decoding.train import TrainConfig, score, train_model

        for name in nets:
            print(f"\n--- {name} ---")
            t0 = time.perf_counter()
            model = build_model(name, n_neurons=session.n_neurons)
            n_params = sum(p.numel() for p in model.parameters())
            print(f"{n_params:,} parameters")

            train_cfg = TrainConfig(
                epochs=args.epochs,
                batch_size=args.batch_size,
                device=args.device,
                seed=args.seed,
                checkpoint=Path("checkpoints") / f"{name}.pt",
            )
            model, history = train_model(
                model,
                X[idx["train"]], y[idx["train"]],
                X[idx["val"]], y[idx["val"]],
                train_cfg,
                verbose=not args.quiet,
            )
            scores = score(model, X[idx["test"]], y[idx["test"]], device=args.device)
            elapsed = time.perf_counter() - t0
            results[name] = {
                **scores.as_dict(),
                "fit_seconds": elapsed,
                "n_params": n_params,
                "best_epoch": history.best_epoch,
            }
            print(f"{name:<10} {scores}  [{elapsed:.1f}s]")

    # --- table ------------------------------------------------------------
    print(f"\n{'model':<12} {'R2':>8} {'corr':>8} {'fit (s)':>9}")
    print("-" * 40)
    for name, r in sorted(results.items(), key=lambda kv: -kv[1]["r2_mean"]):
        print(f"{name:<12} {r['r2_mean']:>8.3f} {r['corr_mean']:>8.3f} {r['fit_seconds']:>9.1f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"config": vars(args) | {"out": str(args.out)}, "results": results}, indent=2, default=str))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
