"""PyTorch autograd bridges for QuantWave TIN (Differentiable*), FuzzyEncoder, and KAN."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from quantwave.ml import (
    DifferentiableAtr,
    DifferentiableBollinger,
    DifferentiableEma,
    DifferentiableKalman,
    DifferentiableMacd,
    DifferentiableRsi,
    FuzzyEncoder,
    KanNetwork,
)


def _require_torch() -> Any:
    try:
        import torch

        return torch
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for quantwave_nn.tin_layers. "
            "Install with `pip install 'quantwave-nn[torch]'`."
        ) from exc


def save_kan_to_json(network: KanNetwork, path: str | Path) -> Path:
    """Writes a trained QuantWave ``KanNetwork`` to JSON for pure-Rust/WASM serving."""
    out = Path(path)
    out.write_text(network.to_json(), encoding="utf-8")
    return out


def load_kan_from_json(path: str | Path) -> KanNetwork:
    """Loads a serialized QuantWave ``KanNetwork`` from JSON."""
    return KanNetwork.from_json(Path(path).read_text(encoding="utf-8"))


def verify_kan_json_parity(
    network: KanNetwork,
    sample_inputs: Sequence[Sequence[float]],
    path: str | Path,
    atol: float = 1e-12,
) -> bool:
    """Round-trips a ``KanNetwork`` through JSON and asserts exact output parity."""
    saved = save_kan_to_json(network, path)
    loaded = load_kan_from_json(saved)
    orig = network.forward_batch(sample_inputs)
    restored = loaded.forward_batch(sample_inputs)
    for row_a, row_b in zip(orig, restored, strict=True):
        for a, b in zip(row_a, row_b, strict=True):
            if abs(a - b) > atol:
                return False
    return True


class KanTorchAdapter:
    """Thin PyTorch-friendly wrapper around ``quantwave.ml.KanNetwork``.

    Trains using QuantWave's native B-spline trainer and exposes tensor-in /
    tensor-out inference plus JSON serialization for Rust/WASM deployment.
    """

    def __init__(self, network: KanNetwork) -> None:
        self.network = network

    @classmethod
    def from_config(
        cls,
        layers: Sequence[int],
        grid_size: int = 5,
        spline_order: int = 3,
        x_min: float = -1.0,
        x_max: float = 1.0,
        seed: int | None = 0,
    ) -> KanTorchAdapter:
        return cls(
            KanNetwork(
                layers=list(layers),
                grid_size=grid_size,
                spline_order=spline_order,
                x_min=x_min,
                x_max=x_max,
                seed=seed,
            )
        )

    def fit(
        self,
        inputs: Any,
        targets: Any,
        epochs: int = 200,
        learning_rate: float = 0.01,
        l1_lambda: float = 1e-4,
        l2: float = 0.0,
        seed: int | None = 0,
        val_split: float | None = None,
    ) -> dict[str, Any]:
        """Fits the underlying ``KanNetwork`` from lists, NumPy arrays, or tensors."""
        x_list = inputs.detach().cpu().tolist() if hasattr(inputs, "detach") else list(inputs)
        y_list = targets.detach().cpu().tolist() if hasattr(targets, "detach") else list(targets)
        return self.network.fit(
            x_list,
            y_list,
            epochs=epochs,
            learning_rate=learning_rate,
            l1_lambda=l1_lambda,
            l2=l2,
            seed=seed,
            val_split=val_split,
        )

    def predict_tensor(self, inputs: Any, dtype: Any = None, device: Any = None) -> Any:
        """Runs batched KAN inference and returns a PyTorch tensor."""
        torch = _require_torch()
        x_list = inputs.detach().cpu().tolist() if hasattr(inputs, "detach") else list(inputs)
        out = self.network.forward_batch(x_list)
        target_dtype = dtype if dtype is not None else torch.float32
        return torch.tensor(out, dtype=target_dtype, device=device)

    def save_json(self, path: str | Path) -> Path:
        return save_kan_to_json(self.network, path)

    @classmethod
    def load_json(cls, path: str | Path) -> KanTorchAdapter:
        return cls(load_kan_from_json(path))


class LearnableEmaLayer:
    """PyTorch ``nn.Module`` wrapping ``quantwave.ml.DifferentiableEma``.

    Uses exact analytical ``dEMA/dspan`` gradients.
    """

    def __new__(
        cls, initial_span: float = 10.0, min_span: float = 1.5, max_span: float = 200.0
    ) -> Any:
        torch = _require_torch()
        base_fn: Any = torch.autograd.Function
        base_mod: Any = torch.nn.Module

        class _EmaFn(base_fn):
            @staticmethod
            def forward(ctx: Any, prices: Any, span: Any) -> Any:
                span_val = float(span.detach().clamp(min_span, max_span).item())
                ind = DifferentiableEma(span=span_val)
                vals, grads = ind.batch(prices.detach().cpu().double().tolist())
                grads_t = torch.tensor(grads, dtype=span.dtype, device=prices.device)
                ctx.save_for_backward(grads_t)
                return torch.tensor(vals, dtype=prices.dtype, device=prices.device)

            @staticmethod
            def backward(ctx: Any, grad_output: Any):
                (grads_t,) = ctx.saved_tensors
                d_span = (grad_output.to(grads_t.dtype) * grads_t).sum().reshape(())
                return None, d_span

        class _Module(base_mod):
            def __init__(self) -> None:
                super().__init__()
                self.span = torch.nn.Parameter(
                    torch.tensor(float(initial_span), dtype=torch.float64)
                )

            def forward(self, prices: Any) -> Any:
                return _EmaFn.apply(prices, self.span)

        return _Module()


class LearnableRsiLayer:
    """PyTorch ``nn.Module`` wrapping ``quantwave.ml.DifferentiableRsi``.

    Uses exact analytical ``dRSI/dspan`` gradients.
    """

    def __new__(
        cls, initial_span: float = 14.0, min_span: float = 2.0, max_span: float = 200.0
    ) -> Any:
        torch = _require_torch()
        base_fn: Any = torch.autograd.Function
        base_mod: Any = torch.nn.Module

        class _RsiFn(base_fn):
            @staticmethod
            def forward(ctx: Any, prices: Any, span: Any) -> Any:
                span_val = float(span.detach().clamp(min_span, max_span).item())
                ind = DifferentiableRsi(span=span_val)
                rsis, _signals, grads = ind.batch(prices.detach().cpu().double().tolist())
                grads_t = torch.tensor(grads, dtype=span.dtype, device=prices.device)
                ctx.save_for_backward(grads_t)
                return torch.tensor(rsis, dtype=prices.dtype, device=prices.device)

            @staticmethod
            def backward(ctx: Any, grad_output: Any):
                (grads_t,) = ctx.saved_tensors
                d_span = (grad_output.to(grads_t.dtype) * grads_t).sum().reshape(())
                return None, d_span

        class _Module(base_mod):
            def __init__(self) -> None:
                super().__init__()
                self.span = torch.nn.Parameter(
                    torch.tensor(float(initial_span), dtype=torch.float64)
                )

            def forward(self, prices: Any) -> Any:
                return _RsiFn.apply(prices, self.span)

        return _Module()


class LearnableMacdLayer:
    """PyTorch ``nn.Module`` wrapping ``quantwave.ml.DifferentiableMacd``.

    Returns ``(macd_line, signal_line)``. Analytical gradients are exact for
    ``d(macd_line)/d(fast_span)``, ``d(macd_line)/d(slow_span)``, and
    ``d(signal_line)/d(signal_span)``.
    """

    def __new__(
        cls,
        initial_fast: float = 12.0,
        initial_slow: float = 26.0,
        initial_signal: float = 9.0,
        min_span: float = 1.5,
        max_span: float = 200.0,
    ) -> Any:
        torch = _require_torch()
        base_fn: Any = torch.autograd.Function
        base_mod: Any = torch.nn.Module

        class _MacdFn(base_fn):
            @staticmethod
            def forward(
                ctx: Any,
                prices: Any,
                fast_span: Any,
                slow_span: Any,
                signal_span: Any,
            ) -> tuple[Any, Any]:
                f_val = float(fast_span.detach().clamp(min_span, max_span - 0.5).item())
                s_val = float(slow_span.detach().clamp(f_val + 0.5, max_span).item())
                g_val = float(signal_span.detach().clamp(min_span, max_span).item())
                ind = DifferentiableMacd(fast_span=f_val, slow_span=s_val, signal_span=g_val)
                macds: list[float] = []
                sigs: list[float] = []
                g_fast: list[float] = []
                g_slow: list[float] = []
                g_sig: list[float] = []
                for p in prices.detach().cpu().double().tolist():
                    m, sg, _h, df, ds, dsg = ind.step(p)
                    macds.append(m)
                    sigs.append(sg)
                    g_fast.append(df)
                    g_slow.append(ds)
                    g_sig.append(dsg)
                ctx.save_for_backward(
                    torch.tensor(g_fast, dtype=fast_span.dtype, device=prices.device),
                    torch.tensor(g_slow, dtype=slow_span.dtype, device=prices.device),
                    torch.tensor(g_sig, dtype=signal_span.dtype, device=prices.device),
                )
                return (
                    torch.tensor(macds, dtype=prices.dtype, device=prices.device),
                    torch.tensor(sigs, dtype=prices.dtype, device=prices.device),
                )

            @staticmethod
            def backward(ctx: Any, grad_macd: Any, grad_sig: Any):
                g_fast, g_slow, g_sig = ctx.saved_tensors
                gm = grad_macd.to(g_fast.dtype) if grad_macd is not None else 0.0
                gs = grad_sig.to(g_sig.dtype) if grad_sig is not None else 0.0
                d_fast = (gm * g_fast).sum().reshape(())
                d_slow = (gm * g_slow).sum().reshape(())
                d_sig = (gs * g_sig).sum().reshape(())
                return None, d_fast, d_slow, d_sig

        class _Module(base_mod):
            def __init__(self) -> None:
                super().__init__()
                self.fast_span = torch.nn.Parameter(
                    torch.tensor(float(initial_fast), dtype=torch.float64)
                )
                self.slow_span = torch.nn.Parameter(
                    torch.tensor(float(initial_slow), dtype=torch.float64)
                )
                self.signal_span = torch.nn.Parameter(
                    torch.tensor(float(initial_signal), dtype=torch.float64)
                )

            def forward(self, prices: Any) -> tuple[Any, Any]:
                return _MacdFn.apply(prices, self.fast_span, self.slow_span, self.signal_span)

        return _Module()


class LearnableAtrLayer:
    """PyTorch ``nn.Module`` wrapping ``quantwave.ml.DifferentiableAtr``.

    Uses exact analytical ``dATR/dspan`` gradients over ``(high, low, close)``.
    """

    def __new__(
        cls, initial_span: float = 14.0, min_span: float = 1.5, max_span: float = 200.0
    ) -> Any:
        torch = _require_torch()
        base_fn: Any = torch.autograd.Function
        base_mod: Any = torch.nn.Module

        class _AtrFn(base_fn):
            @staticmethod
            def forward(ctx: Any, highs: Any, lows: Any, closes: Any, span: Any) -> Any:
                span_val = float(span.detach().clamp(min_span, max_span).item())
                ind = DifferentiableAtr(span=span_val)
                vals, grads = ind.batch(
                    highs.detach().cpu().double().tolist(),
                    lows.detach().cpu().double().tolist(),
                    closes.detach().cpu().double().tolist(),
                )
                grads_t = torch.tensor(grads, dtype=span.dtype, device=closes.device)
                ctx.save_for_backward(grads_t)
                return torch.tensor(vals, dtype=closes.dtype, device=closes.device)

            @staticmethod
            def backward(ctx: Any, grad_output: Any):
                (grads_t,) = ctx.saved_tensors
                d_span = (grad_output.to(grads_t.dtype) * grads_t).sum().reshape(())
                return None, None, None, d_span

        class _Module(base_mod):
            def __init__(self) -> None:
                super().__init__()
                self.span = torch.nn.Parameter(
                    torch.tensor(float(initial_span), dtype=torch.float64)
                )

            def forward(self, highs: Any, lows: Any, closes: Any) -> Any:
                return _AtrFn.apply(highs, lows, closes, self.span)

        return _Module()


class LearnableBollingerLayer:
    """PyTorch ``nn.Module`` wrapping ``quantwave.ml.DifferentiableBollinger``.

    Returns ``(middle, upper, lower, percent_b)`` with exact analytical
    derivatives wrt ``span`` across all four outputs.
    """

    def __new__(
        cls,
        initial_span: float = 20.0,
        num_std: float = 2.0,
        min_span: float = 2.0,
        max_span: float = 200.0,
    ) -> Any:
        torch = _require_torch()
        base_fn: Any = torch.autograd.Function
        base_mod: Any = torch.nn.Module

        class _BollingerFn(base_fn):
            @staticmethod
            def forward(ctx: Any, prices: Any, span: Any) -> tuple[Any, Any, Any, Any]:
                span_val = float(span.detach().clamp(min_span, max_span).item())
                ind = DifferentiableBollinger(span=span_val, num_std=num_std)
                mid: list[float] = []
                up: list[float] = []
                lo: list[float] = []
                pb: list[float] = []
                gm: list[float] = []
                gu: list[float] = []
                gl: list[float] = []
                gp: list[float] = []
                for p in prices.detach().cpu().double().tolist():
                    d = ind.step(p)
                    mid.append(d["middle"])
                    up.append(d["upper"])
                    lo.append(d["lower"])
                    pb.append(d["percent_b"])
                    gm.append(d["grad_middle_span"])
                    gu.append(d["grad_upper_span"])
                    gl.append(d["grad_lower_span"])
                    gp.append(d["grad_percent_b_span"])
                ctx.save_for_backward(
                    torch.tensor(gm, dtype=span.dtype, device=prices.device),
                    torch.tensor(gu, dtype=span.dtype, device=prices.device),
                    torch.tensor(gl, dtype=span.dtype, device=prices.device),
                    torch.tensor(gp, dtype=span.dtype, device=prices.device),
                )
                return (
                    torch.tensor(mid, dtype=prices.dtype, device=prices.device),
                    torch.tensor(up, dtype=prices.dtype, device=prices.device),
                    torch.tensor(lo, dtype=prices.dtype, device=prices.device),
                    torch.tensor(pb, dtype=prices.dtype, device=prices.device),
                )

            @staticmethod
            def backward(
                ctx: Any,
                grad_mid: Any,
                grad_up: Any,
                grad_lo: Any,
                grad_pb: Any,
            ):
                gm, gu, gl, gp = ctx.saved_tensors
                total = gm.new_zeros(())
                for grad_out, anal in (
                    (grad_mid, gm),
                    (grad_up, gu),
                    (grad_lo, gl),
                    (grad_pb, gp),
                ):
                    if grad_out is not None:
                        total = total + (grad_out.to(anal.dtype) * anal).sum()
                return None, total.reshape(())

        class _Module(base_mod):
            def __init__(self) -> None:
                super().__init__()
                self.span = torch.nn.Parameter(
                    torch.tensor(float(initial_span), dtype=torch.float64)
                )

            def forward(self, prices: Any) -> tuple[Any, Any, Any, Any]:
                return _BollingerFn.apply(prices, self.span)

        return _Module()


class LearnableKalmanLayer:
    """PyTorch ``nn.Module`` wrapping ``quantwave.ml.DifferentiableKalman``.

    Learns process noise ``q`` and measurement noise ``r`` with exact
    analytical ``d(estimate)/dq`` and ``d(estimate)/dr`` gradients.
    """

    def __new__(
        cls,
        initial_q: float = 0.01,
        initial_r: float = 1.0,
        min_noise: float = 1e-6,
        max_noise: float = 100.0,
    ) -> Any:
        torch = _require_torch()
        base_fn: Any = torch.autograd.Function
        base_mod: Any = torch.nn.Module

        class _KalmanFn(base_fn):
            @staticmethod
            def forward(ctx: Any, observations: Any, q: Any, r: Any) -> Any:
                q_val = float(q.detach().clamp(min_noise, max_noise).item())
                r_val = float(r.detach().clamp(min_noise, max_noise).item())
                ind = DifferentiableKalman(q=q_val, r=r_val)
                ests: list[float] = []
                g_q: list[float] = []
                g_r: list[float] = []
                for z in observations.detach().cpu().double().tolist():
                    est, _var, dq, dr = ind.step(z)
                    ests.append(est)
                    g_q.append(dq)
                    g_r.append(dr)
                ctx.save_for_backward(
                    torch.tensor(g_q, dtype=q.dtype, device=observations.device),
                    torch.tensor(g_r, dtype=r.dtype, device=observations.device),
                )
                return torch.tensor(ests, dtype=observations.dtype, device=observations.device)

            @staticmethod
            def backward(ctx: Any, grad_output: Any):
                g_q, g_r = ctx.saved_tensors
                dq = (grad_output.to(g_q.dtype) * g_q).sum().reshape(())
                dr = (grad_output.to(g_r.dtype) * g_r).sum().reshape(())
                return None, dq, dr

        class _Module(base_mod):
            def __init__(self) -> None:
                super().__init__()
                self.q = torch.nn.Parameter(torch.tensor(float(initial_q), dtype=torch.float64))
                self.r = torch.nn.Parameter(torch.tensor(float(initial_r), dtype=torch.float64))

            def forward(self, observations: Any) -> Any:
                return _KalmanFn.apply(observations, self.q, self.r)

        return _Module()


class FuzzyEncodingLayer:
    """PyTorch ``nn.Module`` wrapping ``quantwave.ml.FuzzyEncoder``.

    Encodes any tensor ``(...)`` into fuzzy memberships ``(..., n_terms)`` with
    exact analytical input gradients ``d(mu_k)/dx``.
    """

    def __new__(cls, encoder: FuzzyEncoder | str = "rsi") -> Any:
        torch = _require_torch()
        base_fn: Any = torch.autograd.Function
        base_mod: Any = torch.nn.Module
        if isinstance(encoder, str):
            presets = {
                "rsi": FuzzyEncoder.rsi,
                "adx": FuzzyEncoder.adx,
                "hurst": FuzzyEncoder.hurst,
                "candle_body_ratio": FuzzyEncoder.candle_body_ratio,
            }
            if encoder not in presets:
                raise ValueError(f"Unknown fuzzy preset {encoder!r}; choose from {sorted(presets)}")
            enc = presets[encoder]()
        else:
            enc = encoder
        n_terms = len(enc.term_names())

        class _FuzzyFn(base_fn):
            @staticmethod
            def forward(ctx: Any, x: Any) -> Any:
                flat = x.detach().cpu().double().reshape(-1).tolist()
                vals = enc.encode_batch(flat)
                derivs = [d for v in flat for d in enc.derivatives(v)]
                out_shape = (*x.shape, n_terms)
                ctx.save_for_backward(
                    torch.tensor(derivs, dtype=x.dtype, device=x.device).reshape(out_shape)
                )
                return torch.tensor(vals, dtype=x.dtype, device=x.device).reshape(out_shape)

            @staticmethod
            def backward(ctx: Any, grad_output: Any):
                (derivs,) = ctx.saved_tensors
                dx = (grad_output * derivs).sum(dim=-1)
                return (dx,)

        class _Module(base_mod):
            def __init__(self) -> None:
                super().__init__()
                self.encoder = enc
                self.term_names = enc.term_names()
                self.num_terms = n_terms

            def forward(self, x: Any) -> Any:
                return _FuzzyFn.apply(x)

        return _Module()
