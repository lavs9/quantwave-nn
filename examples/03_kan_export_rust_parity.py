"""Train a B-spline KanNetwork in Python and verify exact JSON round-trip parity."""

from __future__ import annotations

import math
from pathlib import Path
from tempfile import TemporaryDirectory

from quantwave_nn import KanTorchAdapter, load_kan_from_json, verify_kan_json_parity


def main() -> None:
    x_train = [[i / 25.0 - 1.0, math.cos(i / 8.0)] for i in range(51)]
    y_train = [[0.5 * math.sin(math.pi * x[0]) + 0.3 * x[1]] for x in x_train]

    adapter = KanTorchAdapter.from_config(layers=[2, 6, 1], grid_size=5, spline_order=3, seed=0)
    history = adapter.fit(x_train, y_train, epochs=250, learning_rate=0.02, val_split=0.2)
    print(f"fit summary keys={sorted(history.keys())}")

    with TemporaryDirectory() as tmpdir:
        out_path = Path(tmpdir) / "kan_model.json"
        ok = verify_kan_json_parity(adapter.network, x_train[:10], out_path, atol=1e-12)
        reloaded = load_kan_from_json(out_path)
        sample_out = reloaded.forward_batch(x_train[:3])
        print(f"json parity ok={ok} sample_out={sample_out}")


if __name__ == "__main__":
    main()
