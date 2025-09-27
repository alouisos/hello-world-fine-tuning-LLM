# GPU-enabled Dockerfile for QLoRA fine-tuning of Mistral‑7B (CUDA 12.1)
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive     PYTHONUNBUFFERED=1     PIP_NO_CACHE_DIR=1

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends     python3.11 python3.11-venv python3.11-distutils     git wget curl ca-certificates build-essential  && ln -s /usr/bin/python3.11 /usr/bin/python  && curl -sS https://bootstrap.pypa.io/get-pip.py | python  && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# Install CUDA-matched PyTorch first (CU121 wheels)
RUN pip install --upgrade pip  && pip install --index-url https://download.pytorch.org/whl/cu121     torch torchvision torchaudio

# Core libs for QLoRA fine-tuning
RUN pip install     'transformers>=4.44.2'     'datasets>=2.20.0'     'accelerate>=0.34.2'     'trl>=0.9.6'     'peft>=0.12.0'     'bitsandbytes>=0.44.1'     'evaluate>=0.4.2'     'tensorboard>=2.17.1'     'einops>=0.8.0'     'sentencepiece>=0.2.0'     'protobuf<6'

ENV HF_HOME=/workspace/.cache/huggingface

COPY src/ /workspace/src/

# Default command is a quick dry-run sanity check (override in compose)
CMD ["python", "src/train.py", "--dry_run"]
