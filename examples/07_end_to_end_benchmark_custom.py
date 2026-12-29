"""Programmatic benchmark usage on synthetic or custom CSV/Parquet OHLCV data."""

from __future__ import annotations

import sys

from quantwave_nn.benchmark import generate_multi_regime_ohlcv, load_ohlcv, run_benchmark


def main() -> None:
    df = load_ohlcv(sys.argv[1]) if len(sys.argv) > 1 else generate_multi_regime_ohlcv(n=900)
    results, pbo = run_benchmark(
        df,
        feature_cols=("ret_1", "vol_20", "mom_5", "mom_20"),
        seq_len=16,
        n_splits=4,
        fold_idx=2,
        epochs=4,
    )

    print(f"{'Model':22s} {'Acc':>7s} {'Obs SR':>8s} {'PSR':>7s} {'DSR':>7s}")
    print("-" * 56)
    for res in results:
        print(
            f"{res.name:22s} {res.accuracy:7.3f} {res.observed_sr:8.3f} "
            f"{res.psr:7.3f} {res.dsr:7.3f}"
        )
    print(f"\nPBO={pbo['pbo']:.3f}  mean_logit={pbo['mean_logit']:.3f}")


if __name__ == "__main__":
    main()
