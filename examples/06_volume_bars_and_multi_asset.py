"""Information-driven volume bars and 4D multi-asset tensor construction."""

from __future__ import annotations

import numpy as np

from quantwave_nn import build_multi_asset_fold, build_volume_bar_records
from quantwave_nn.benchmark import generate_multi_regime_ohlcv


def main() -> None:
    df = generate_multi_regime_ohlcv(n=600, seed=11)
    closes = df["close"].to_list()
    volumes = df["volume"].to_list()

    vbars = build_volume_bar_records(closes, volumes, bucket_size=100_000.0)
    print(f"volume bars={len(vbars)} first={vbars[0] if vbars else None}")

    # Align 3 assets with identical (T, F) shape into a 4D (N, A, T_win, F) tensor.
    rng = np.random.default_rng(1)
    assets = [rng.normal(size=(120, 4)) for _ in range(3)]
    tensor, keep_mask = build_multi_asset_fold(assets, seq_len=16, layout="bar_major")
    print(f"multi-asset tensor shape={tensor.shape} valid_windows={int(keep_mask.sum())}")


if __name__ == "__main__":
    main()
