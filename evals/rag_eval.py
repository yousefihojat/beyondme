"""Document evaluation: `uv run python -m evals.rag_eval [--model ...]`.

The code lives in beyondme.evaluation.rag_eval (the model manager uses it too).
"""

from beyondme.evaluation.rag_eval import main

if __name__ == "__main__":
    raise SystemExit(main())
