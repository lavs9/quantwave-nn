# Contributing to quantwave-nn

Thanks for contributing to `quantwave-nn`!

## Setup

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

## Checks (matching CI)

```bash
ruff check src tests examples
ruff format --check src tests examples
mypy src
pytest -v
```

## Guidelines

- Keep framework-agnostic Rust/Polars primitives in [`quantwave`](https://github.com/lavs9/quantwave), not here.
- Every causal backbone must have a causality / leakage test in `tests/`.
- Keep `examples/` standalone, formatted with `ruff`, and clear about whether PyTorch is required.
- Releases publish to PyPI via OIDC Trusted Publishing on `v*` tags (`.github/workflows/release.yml`).
