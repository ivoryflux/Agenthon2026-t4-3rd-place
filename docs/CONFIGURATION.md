# Configuration

The agent is configured only through environment variables. This page lists every variable the code
reads, its default in the code, and its value in the scored Final image.

## Set by the platform

| Variable | Read in | Default | Purpose |
|---|---|---|---|
| `MODEL_ENDPOINT` | `agent/llm.py` | unset | Origin of the OpenAI-compatible server; the agent posts to `$MODEL_ENDPOINT/v1/chat/completions`. **When unset, no model is called** and the model-free answer is final. |
| `MODEL_TOKEN` | `agent/llm.py` | empty | Sent as `Authorization: Bearer ...`. |
| `MODEL_NAME` | `agent/llm.py` | `house` | The `model` field of each request. |

## Baked into the image (build arguments)

The `Dockerfile` turns these five build arguments into environment variables of the same name.

| Variable | Read in | Default in code | Dockerfile default | **Final image** | Purpose |
|---|---|---|---|---|---|
| `PLUTO_SAMPLES` | `agent/cli.py` | 5 | 5 | **5** | Replies per batch of entities. Lowered automatically when a unit needs more batches than the request budget allows; at most 3 when thinking is on. |
| `PLUTO_BLEND` | `agent/cli.py` | 0.5 | 0.5 | **0.5** | Final point = reference + blend × (model − reference). 1.0 uses the model's point as it is. |
| `PLUTO_WIDEN` | `agent/cli.py` | 2.0 | 2.0 | **2.0** | Multiplier on the model's interval half-widths. |
| `PLUTO_THINKING` | `agent/llm.py` | off | off | **off** | `on`, `1` or `true` turns on the model's thinking mode for forecast calls (batches of at most 5 entities). The reasons call always runs without it. |
| `PLUTO_BASERATE` | `agent/model.py` | off | off | **on** | Adds the base-rate instruction to classification prompts. The Final image was built with `--build-arg PLUTO_BASERATE=on`. |

## Optional, unset in the Final image

| Variable | Read in | Default | Purpose |
|---|---|---|---|
| `PLUTO_MODEL` | `agent/cli.py` | on | `off` skips the model stage even when `MODEL_ENDPOINT` is set. |
| `PLUTO_REASONS` | `agent/cli.py` | on | `off` skips `submitted_reasons` and frees the 90 seconds kept for them. |
| `PLUTO_MAX_CALLS` | `agent/llm.py` | 20 | Requests per unit, never more than the rules' 25. |
| `PLUTO_WORKERS` | `agent/cli.py` | 4 | Model requests in flight at the same time. |
| `PLUTO_EXTRA_BODY` | `agent/llm.py` | none | A JSON object merged into every request body, for providers with their own switches (`.env.example` uses it for OpenRouter). |
| `PLUTO_TIMEOUT_S` | `agent/cli.py` | the unit's `card.toml` limit (600 s) | Local tests only: overrides the time limit. |
| `PLUTO_FREE_RATE_LIMITS` | `agent/llm.py` | off | `1`: a provider's HTTP 429 does not use up the request budget. Set by `scripts/local_check.py --env-file`; local testing only. |
| `PLUTO_STREAM` | `agent/llm.py` | off | `1`: stream replies, so a dead connection is noticed after 90 seconds. Set by `scripts/local_check.py --env-file`; local testing only. |
| `PLUTO_BACKOFF_SCALE` | `agent/llm.py` | 1 | Offline tests only: shrinks retry waits. |

The `Dockerfile` also sets `PYTHONPATH=/opt/pluto`, `HOME=/tmp`, `PYTHONDONTWRITEBYTECODE=1` and
`PYTHONUNBUFFERED=1`. `scripts/local_check.py` passes `QFBENCH_SEED=0` (and, without a model,
`QFBENCH_NETWORK=none`) to imitate the platform. The agent does not read either of them.

## Fixed constants

All other numbers are constants in the code: the time budget in `agent/cli.py`, the request and
retry limits in `agent/llm.py`, the prompt sizes, temperatures, seeds and interval rules in
`agent/model.py`, retrieval sizes in `agent/retrieve.py`, the revision-band rule in
`agent/vintage.py` and the reasons limits in `agent/reasons.py`. [METHOD.md](../METHOD.md) explains
what each does, and [ARTIFACT_PROVENANCE.md](../ARTIFACT_PROVENANCE.md) records how each was
chosen.
