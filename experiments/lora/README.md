# LoRA experiment (Phase 8b)

Can a LoRA teach Gemma 4 E4B the habits Gemma 4 26B has in BeyondMe? Result and
decision: [docs/adr/0008-lora-experiment.md](../../docs/adr/0008-lora-experiment.md),
numbers: [results.json](results.json). Short answer: no - the LoRA is not used.

Everything runs on this Mac. Large files live in `~/BeyondMeData/lora`, not in
the repository. Needs Apple silicon, about 15 GB free disk, and Ollama 0.40.

```bash
uv sync --group lora                                   # mlx-lm 0.32.2

# 1. Base model: mlx-community/gemma-4-e4b-it-4bit into ~/BeyondMeData/lora/base-e4b-4bit,
#    then replace its chat_template.jinja with the canonical Gemma 4 small-model template
#    (Ollama's model/renderers/testdata/gemma4_e2b_chat_template.jinja2, v0.40.21).

# 2. Training data: the 26B answers the training questions (about 30 minutes)
uv run python experiments/lora/make_questions.py       # writes train_questions.json
uv run python experiments/lora/make_dataset.py         # -> ~/BeyondMeData/lora/data

# 3. Train, fuse, import into Ollama, measure
experiments/lora/run_experiment.sh train               # about 50 minutes
CHECKPOINT=100 experiments/lora/run_experiment.sh fuse
experiments/lora/run_experiment.sh import              # beyondme-e4b-base, beyondme-e4b-lora
experiments/lora/run_experiment.sh measure             # the model manager's audition
```

| File | What it does |
|---|---|
| `train_docs/` | 12 made-up documents (de, en, fa), none used by the evaluation |
| `make_questions.py` | 106 training questions with checks -> `train_questions.json` |
| `make_dataset.py` | the teacher answers through BeyondMe's chat code; good answers become examples |
| `lora_config.yaml` | LoRA settings for mlx-lm |
| `train.py` | mlx-lm's trainer with a loss on the answer tokens only |
| `save_text_model.py` | saves the base the same way the fused model is saved |
| `prepare_for_ollama.py` | makes an mlx-lm Gemma 4 E4B loadable by Ollama's MLX runner |
| `run_experiment.sh` | the steps above |
