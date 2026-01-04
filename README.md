# Mini GPT Project

A minimal text-generation CLI built on Hugging Face Transformers. Configure a model in YAML, supply a prompt, and get sampled completions from a causal language model.

## Features
- Config-driven model and generation settings (`config/model_config.yaml`).
- CLI flow with interactive prompt fallback.
- Generation controls: `max_new_tokens`, `temperature`, `top_p`, `repetition_penalty`, `num_return_sequences`.
- Runs on CPU by default; can be extended for GPU use.

## Installation
1) Create and activate a virtual environment (recommended):
   ```bash
   python -m venv .venv
   .venv\\Scripts\\activate
   ```
2) Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Configuration
Edit `config/model_config.yaml` to pick the model and sampling behavior:
```yaml
model:
  name: distilgpt2            # any Hugging Face causal LM id
  max_new_tokens: 80          # number of tokens to generate
  temperature: 0.9            # higher = more random
  top_p: 0.95                 # nucleus sampling cutoff
  repetition_penalty: 1.1     # discourage repeats
  # num_return_sequences: 1   # optional, defaults to 1 in code

runtime:
  device: cpu                 # target device (cpu/cuda)
```
`runtime.device` is present for future GPU use; the current loader runs on CPU unless you update `src/llm/model_loader.py` to move the model to the chosen device.

## Usage
From the project root after installation:
```bash
python -m src.app --config config/model_config.yaml --prompt "Write a short poem about the sea"
```
- Omit `--prompt` to be asked interactively.
- Use a different config path via `--config`.

Example output (truncated):
```
--- Generated Text ---
[1] Write a short poem about the sea... waves roll over the moonlit sand
------------------------------------------------------------
```

## Project Structure
- `src/app.py` – CLI entrypoint wiring config, model loading, and generation.
- `src/llm/model_loader.py` – loads tokenizer/model (add device handling if using GPU).
- `src/llm/generator.py` – wraps `model.generate` with common sampling options.
- `src/utils/config_loader.py` – YAML loader with basic validation.
- `config/` – default model/runtime configuration.
- `data/` – optional cache/outputs/prompt storage.
- `notebooks/`, `examples/` – space for experiments.
- `tests/` – add your tests here; run with `pytest`.

## Troubleshooting
- If you see `load_model() got an unexpected keyword argument 'device'`, update `src/llm/model_loader.py` to accept a `device` argument and move the model/tokenizer accordingly, or remove the `device` keyword in `src/app.py` for CPU-only use.
- GPU runs require moving the model/tensors to CUDA and ensuring the model fits in memory.
