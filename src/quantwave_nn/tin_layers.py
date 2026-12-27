"""PyTorch autograd bridges for QuantWave TIN (Differentiable*) and KAN JSON export."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from quantwave.ml import DifferentiableEma, DifferentiableRsi, KanNetwork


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


class LearnableEmaLayer:
    """PyTorch ``nn.Module`` wrapping ``quantwave.ml.DifferentiableEma``.

    Uses analytical ``dEMA/dspan`` gradients.
    """

    def __new__(cls, initial_span: float = 10.0, min_span: float = 1.5, max_span: float = 200.0):
        torch = _require_torch()

        class _EmaFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx: Any, prices: Any, span: Any) -> Any:
                span_val = float(span.detach().clamp(min_span, max_span).item())
                ind = DifferentiableEma(span=span_val)
                vals, grads = ind.batch(prices.detach().cpu().double().tolist())
                grads_t = torch.tensor(grads, dtype=prices.dtype, device=prices.device)
                ctx.save_for_backward(grads_t)
                return torch.tensor(vals, dtype=prices.dtype, device=prices.device)

            @staticmethod
            def backward(ctx: Any, grad_output: Any):
                (grads_t,) = ctx.saved_tensors
                d_span = (grad_output * grads_t).sum().reshape(())
                return None, d_span

        class _Module(torch.nn.Module):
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

    Uses analytical ``dRSI/dspan`` gradients.
    """

    def __new__(cls, initial_span: float = 14.0, min_span: float = 2.0, max_span: float = 200.0):
        torch = _require_torch()

        class _RsiFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx: Any, prices: Any, span: Any) -> Any:
                span_val = float(span.detach().clamp(min_span, max_span).item())
                ind = DifferentiableRsi(span=span_val)
                rsis, _signals, grads = ind.batch(prices.detach().cpu().double().tolist())
                grads_t = torch.tensor(grads, dtype=prices.dtype, device=prices.device)
                ctx.save_for_backward(grads_t)
                return torch.tensor(rsis, dtype=prices.dtype, device=prices.device)

            @staticmethod
            def backward(ctx: Any, grad_output: Any):
                (grads_t,) = ctx.saved_tensors
                d_span = (grad_output * grads_t).sum().reshape(())
                return None, d_span

        class _Module(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.span = torch.nn.Parameter(
                    torch.tensor(float(initial_span), dtype=torch.float64)
                )

            def forward(self, prices: Any) -> Any:
                return _RsiFn.apply(prices, self.span)

        return _Module()
