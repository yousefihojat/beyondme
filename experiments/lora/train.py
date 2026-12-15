"""mlx_lm.lora with a lighter loss: the output layer only runs on the answer tokens.

    uv run --group lora python experiments/lora/train.py -c experiments/lora/lora_config.yaml ...

Same arguments as mlx_lm.lora. Gemma's output layer scores all 262,144 vocabulary entries; the
standard loss does that for every position of the prompt (up to 3,000 here) and then keeps only
the answer (about 40 tokens). On the M2 Pro that single large job made macOS stop the training
("Impacting Interactivity"). This loss computes the same cross-entropy over the same answer
tokens, but runs the output layer on those positions only.

Batches are one example (batch_size 1), so the answer span can be read as plain numbers; the
training step must therefore not be compiled (MLX_DISABLE_COMPILE=1, set by run_experiment.sh).
"""

from __future__ import annotations

import os
from functools import partial

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import lora
from mlx_lm.tuner import trainer


def answer_only_loss(model, batch, lengths):
    if batch.shape[0] != 1:
        raise ValueError("answer_only_loss expects batch_size 1")
    inputs, targets = batch[:, :-1], batch[:, 1:]
    offset, length = (int(v) for v in lengths[0].tolist())
    # Input position i predicts token i + 1; the answer is tokens offset .. length - 1.
    first, last = max(offset - 1, 0), min(length - 1, inputs.shape[1])
    text_model = model.language_model if hasattr(model, "language_model") else model
    hidden = text_model.model(inputs)[:, first:last]
    if text_model.tie_word_embeddings:
        logits = text_model.model.embed_tokens.as_linear(hidden)
    else:
        logits = text_model.lm_head(hidden)
    if text_model.final_logit_softcapping is not None:
        cap = text_model.final_logit_softcapping
        logits = mx.tanh(logits / cap) * cap
    ce = nn.losses.cross_entropy(logits, targets[:, first:last])
    ntoks = mx.array(ce.size)
    return ce.astype(mx.float32).sum() / ntoks, ntoks


def main() -> None:
    if os.environ.get("MLX_DISABLE_COMPILE") != "1":
        raise SystemExit("set MLX_DISABLE_COMPILE=1 (the loss reads the answer span as numbers)")
    lora.train = partial(trainer.train, loss=answer_only_loss)
    lora.evaluate = partial(trainer.evaluate, loss=answer_only_loss)
    lora.main()


if __name__ == "__main__":
    main()
