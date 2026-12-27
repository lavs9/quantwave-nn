"""End-to-end benchmark smoke test validating triple-barrier, PSR, DSR, and PBO."""

import numpy as np
import pytest

from quantwave_nn.benchmark import generate_multi_regime_ohlcv, run_benchmark


def test_multi_regime_benchmark_reports_psr_dsr_pbo():
    pytest.importorskip("torch")
    df = generate_multi_regime_ohlcv(n=480, seed=7)
    results, pbo_out = run_benchmark(df, seq_len=10, n_splits=3, fold_idx=2, epochs=2)
    names = {r.name for r in results}
    assert {
        "MLP",
        "Conv1D",
        "LSTM",
        "CausalMHAttention",
        "TinStemLSTM",
        "RegimeGatedEnsemble",
    } == names
    for r in results:
        assert np.isfinite(r.oos_mse)
        assert 0.0 <= r.accuracy <= 1.0
        assert 0.0 <= r.psr <= 1.0
        assert 0.0 <= r.dsr <= 1.0
    assert 0.0 <= pbo_out["pbo"] <= 1.0
