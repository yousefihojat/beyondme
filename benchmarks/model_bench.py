"""Benchmark local models: `uv run python -m benchmarks.model_bench [--models ...]`.

The code lives in beyondme.evaluation.model_bench (the model manager uses it too).
"""

from beyondme.evaluation.model_bench import main

if __name__ == "__main__":
    raise SystemExit(main())
