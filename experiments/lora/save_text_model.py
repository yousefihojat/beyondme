"""Saves the base model the same way mlx_lm.fuse saves the trained one, but without an adapter.

    uv run --group lora python experiments/lora/save_text_model.py BASE_DIR OUT_DIR

mlx-lm loads only the text part of Gemma 4, so the fused model has no image or audio encoder.
Saving the base through the same path makes the two models differ only by the LoRA.
"""

import sys
from pathlib import Path

from mlx_lm.utils import load, save


def main() -> None:
    source, target = sys.argv[1], Path(sys.argv[2])
    model, tokenizer, config = load(source, return_config=True)
    save(target, source, model, tokenizer, config, donate_model=False)


if __name__ == "__main__":
    main()
