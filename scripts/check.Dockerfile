# SPDX-License-Identifier: MIT
# Linux image that runs the organizers' checks for scripts/local_check.py. Their scorer code opens
# files with Linux-only calls (O_DIRECTORY, dir_fd), so on Windows the checks run in here; the repo
# (with kit/) is mounted at /repo at run time, so nothing from the repo is copied in.
# NOT the submission image. Build once on the PC (cached afterwards):
#   docker build -f scripts/check.Dockerfile -t pluto-t4-check .
FROM python:3.13-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

# The toolkit tag we pin, plus only the judge's tokenizers (no torch, no model weights).
RUN pip install --no-cache-dir \
        "qfbench2-common @ git+https://github.com/Agenthon-2026/Agenthon2026-public.git@v2.6.0#subdirectory=common" \
        transformers==5.18.0 sentencepiece==0.2.2 protobuf==7.36.2 pytest

ENV HF_HOME=/opt/hf
RUN python -c "from transformers import AutoTokenizer as T; [T.from_pretrained(m) for m in ('cross-encoder/nli-deberta-v3-large', 'MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli')]"

ENV HF_HUB_OFFLINE=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /repo
