# Mistral‑7B Fine‑Tuning in Docker (QLoRA + TRL)

This project fine‑tunes **Mistral‑7B‑Instruct‑v0.2** on the **`yahma/alpaca-cleaned`** dataset via **QLoRA** using Docker + GPU.

> ⚠️ You need an NVIDIA GPU with recent drivers and `nvidia-container-toolkit` installed.

## Quick Start

```bash
docker compose up --build
```

- Checkpoints (LoRA adapters): `./outputs/...`
- TensorBoard logs: `./logs`

View logs:
```bash
docker compose logs -f
```

### Change dataset/model
Edit `.env`:
- `DATASET_NAME` (e.g., `yahma/alpaca-cleaned`)
- `MODEL_NAME` (e.g., `mistralai/Mistral-7B-Instruct-v0.2`)

Or use a local JSONL:
- Set `DATASET_NAME=` (empty)
- Put your file path in `DATA_PATH` (fields: instruction, input, output)

### Merge LoRA (optional)
To export full weights (for inference without PEFT), run after training:
```bash
docker compose run --rm trainer python src/merge_lora.py   --base ${MODEL_NAME}   --adapter ${OUTPUT_DIR}   --out outputs/mistral7b-merged
```

> **Licensing**: `yahma/alpaca-cleaned` is derived from Alpaca-style instruction data. Review licensing/terms for your use case (non‑commercial vs commercial). This scaffold is provided for demo/educational purposes.
