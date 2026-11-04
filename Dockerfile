# SPDX-License-Identifier: MIT
# Team Pluto - Agenthon 2026 Track 4 (Explainability) agent image.
# The harness runs: docker run <image> analyze --task /input/task.json --corpus /input/corpus/ --out /output/answer.json
# Build (from the repo root, on the PC; full commands in README.md):
#   docker buildx build --platform linux/amd64 --provenance=false --sbom=false -t ghcr.io/solaimank05/agenthon-pluto-t4:v1 --push .
FROM python:3.13-slim

# Variant knobs for A/B uploads, e.g. docker build --build-arg PLUTO_BLEND=1 ... (see agent/model.py)
ARG PLUTO_BLEND=0.5
ARG PLUTO_WIDEN=2.0
ARG PLUTO_SAMPLES=5
ARG PLUTO_THINKING=off
ARG PLUTO_BASERATE=off
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/opt/pluto \
    HOME=/tmp \
    PLUTO_BLEND=${PLUTO_BLEND} \
    PLUTO_WIDEN=${PLUTO_WIDEN} \
    PLUTO_SAMPLES=${PLUTO_SAMPLES} \
    PLUTO_THINKING=${PLUTO_THINKING} \
    PLUTO_BASERATE=${PLUTO_BASERATE}

# Standard library only: nothing to install. Byte-compile at build time, since the root fs is
# read-only at run time.
COPY agent/ /opt/pluto/agent/
RUN python -m compileall -q /opt/pluto/agent && mkdir -p /output

LABEL qfbench2.interface_version="2.0" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.title="agenthon-pluto-t4" \
      org.opencontainers.image.source="https://github.com/SolaimanK05/agenthon-pluto-t4"

# Platform: uid 65534, read-only root fs, 64 MiB noexec /tmp, writable /output only.
USER 65534:65534
WORKDIR /tmp
# "analyze" arrives as the first argument; the CLI accepts it as a leading positional.
ENTRYPOINT ["python", "-m", "agent"]
CMD ["analyze"]
