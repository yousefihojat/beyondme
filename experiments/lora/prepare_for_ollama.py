"""Makes a text-only Gemma 4 E4B saved by mlx-lm loadable by Ollama 0.40's MLX runner.

    uv run --group lora python experiments/lora/prepare_for_ollama.py MODEL_DIR

1. mlx-lm saves only the text model but keeps "audio_config" in config.json; Ollama then
   refuses to load it ("config declares a gemma4_audio tower but audio_tower weights are
   missing"). Encoder settings without weights are removed.
2. In Gemma 4 E2B/E4B the last `num_kv_shared_layers` layers reuse the keys and values of the
last earlier layer of the same type (the donor); their own k_proj, v_proj and k_norm are never
used. MLX conversions leave them out, but Ollama 0.40 refuses to load a layer without them
("layer 24: missing attention k projection"), although it then uses the donor's keys and values
(mlxrunner/model/gemma4). This copies the donor's tensors into each shared layer, so the
shapes are right and the model computes exactly the same thing.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import mlx.core as mx

PARTS = ("self_attn.k_proj.weight", "self_attn.k_proj.scales", "self_attn.k_proj.biases",
         "self_attn.v_proj.weight", "self_attn.v_proj.scales", "self_attn.v_proj.biases",
         "self_attn.k_norm.weight")
PREFIX = "language_model.model.layers"


def donors(config: dict) -> dict[int, int]:
    """Shared layer -> donor layer, the same rule as Ollama and mlx-lm use."""
    text = config.get("text_config", config)
    types, total, shared = text["layer_types"], text["num_hidden_layers"], text["num_kv_shared_layers"]
    first = total - shared
    result = {}
    for layer in range(first, total):
        earlier = [j for j in range(first) if types[j] == types[layer]]
        if earlier:
            result[layer] = earlier[-1]
    return result


def drop_unused_encoders(config: dict, names: set[str]) -> list[str]:
    dropped = []
    for key, prefix in (("audio_config", "audio_tower."), ("vision_config", "vision_tower.")):
        if key in config and not any(n.startswith(prefix) for n in names):
            del config[key]
            dropped.append(key)
    return dropped


def main() -> None:
    folder = Path(sys.argv[1])
    config_path = folder / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    index_path = folder / "model.safetensors.index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    dropped = drop_unused_encoders(config, set(index["weight_map"]))
    if dropped:
        config_path.write_text(json.dumps(config, indent=4), encoding="utf-8")
        print(f"removed {', '.join(dropped)} (no weights) in {folder}")
    files = sorted(set(index["weight_map"].values()))
    if len(files) != 1:
        raise SystemExit(f"expected one weights file, found {files}")
    weights_path = folder / files[0]
    weights, metadata = mx.load(str(weights_path), return_metadata=True)

    added = 0
    for layer, donor in donors(config).items():
        for part in PARTS:
            name, source = f"{PREFIX}.{layer}.{part}", f"{PREFIX}.{donor}.{part}"
            if name not in weights and source in weights:
                weights[name] = weights[source]
                index["weight_map"][name] = files[0]
                added += 1
    if not added:
        print("nothing to add")
        return
    partial = weights_path.with_name(weights_path.stem + ".part.safetensors")  # MLX adds the suffix otherwise
    mx.save_safetensors(str(partial), weights, metadata=metadata)
    partial.replace(weights_path)
    index["weight_map"] = dict(sorted(index["weight_map"].items()))
    index_path.write_text(json.dumps(index, indent=2), encoding="utf-8")
    print(f"added {added} placeholder tensors in {folder}")


if __name__ == "__main__":
    main()
