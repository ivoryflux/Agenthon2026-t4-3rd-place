# Reproducing the entry

This guide runs my scored container (or a rebuild of it) on the public Track 4 units, checks every
answer with the organizers' own code, and runs my tests. The commands are for bash on Linux or
macOS. I developed on Windows with PowerShell; there, write `${PWD}` for `$PWD` and end continued
lines with a backtick instead of `\`.

**What this reproduces:** the method, the answer format, the checks and the run times. It cannot
reproduce the official score. The Final units are sealed, the public units ship no outcomes, the
House model was served by the organizers, and the model's replies vary between runs (see the end of
this page).

## What you need

- Docker, able to run linux/amd64 images (Docker Desktop on an Apple-silicon Mac emulates it).
- git.
- For the checks and tests: Python 3.13 or newer.
- For runs with a model: an OpenAI-compatible endpoint that serves Nemotron 3 Super (step 5).

## 1. Get this repository and the organizers' kit

```bash
git clone https://github.com/SolaimanK05/agenthon2026-pluto-explainability
cd agenthon2026-pluto-explainability
git clone https://github.com/Agenthon-2026/track4-analysis-public kit
git -C kit checkout 72b0b5d
```

The kit holds the public units and the scorer code. Commit `72b0b5d` is the last one I tested
against. A newer commit should work too, but the organizers change the kit from time to time. On
Windows, clone the kit with `git clone -c core.autocrlf=false ...` so its shell scripts keep their
line endings. `kit/` is git-ignored here.

## 2. Get the image

**The scored image, by digest** (recommended):

```bash
IMAGE=ghcr.io/solaimank05/agenthon-pluto-t4@sha256:fc91e4bf987636bcc67c885724e73f495cd66d20d8291f646082738abf529610
docker pull "$IMAGE"
```

The image is public and needs no login. If `docker pull` says `denied`, Docker is sending an old
or expired saved login for `ghcr.io`: run `docker logout ghcr.io` and pull again.

**Or rebuild it from this repository.** The Final image was built from these files with one build
argument. To also use the same base image, pin it first:

```bash
docker pull --platform linux/amd64 python@sha256:8fb4cfa1a2616d7b8e0c2175cc6ad68f5729c34ea8488c0b360d2934b7be9024
docker tag python@sha256:8fb4cfa1a2616d7b8e0c2175cc6ad68f5729c34ea8488c0b360d2934b7be9024 python:3.13-slim
docker build --platform linux/amd64 --build-arg PLUTO_BASERATE=on -t pluto-t4:rebuild .
IMAGE=pluto-t4:rebuild
```

The first two lines are optional. They make Docker's default builder use the exact `python:3.13-slim`
the Final was built on, instead of whatever that tag points to today. A rebuilt image never has the
Final's digest, because build metadata differs, but its agent files are the same. Check that with
the comparison in [METHOD.md](../METHOD.md#verifying-the-code). **Do not leave out
`--build-arg PLUTO_BASERATE=on`**: the `Dockerfile` default is `off`, and the Final ran with `on`.

I tested this rebuild on 4 November 2026 with Docker Desktop on Windows. The build used the pinned
base image, and the rebuilt image's four base layers were identical to the Final image's. Its 13
agent files were byte-identical, and its settings were the same. Only the two layers holding the
copied and compiled agent files differed, because they record the files' timestamps.
Afterwards, `docker pull python:3.13-slim` points that tag back at the current base image.

## 3. Run one unit without a model

With no model endpoint configured, the agent writes its model-free answer and exits 0:

```bash
mkdir -p out && chmod 777 out
docker run --rm --platform linux/amd64 --network none --read-only \
  --tmpfs /tmp:rw,noexec,nosuid,size=64m --user 65534:65534 \
  -v "$PWD/kit/units/t4-auction-btc-202411-us7:/input:ro" -v "$PWD/out:/output" \
  "$IMAGE" analyze --task /input/task.json --corpus /input/corpus/ --out /output/answer.json
cat out/answer.json
```

These are the platform's restrictions: user 65534, a read-only root file system, a 64 MiB `noexec`
`/tmp` and a writable `/output`. The `chmod` lets user 65534 write to the folder on a Linux host.
The log on standard error shows the unit, the model-free predictions and the time taken.

## 4. Run and check every public unit

`scripts/local_check.py` runs the image on all eleven public units with the platform's settings,
then checks each answer with:

- the published answer schema;
- the kit's `check_claim_rules` and `claim_penalty_preview` (the scorer's claim rules and the
  faithfulness factor, without the NLI judge);
- the kit's `check_submitted_reasons`, when an answer has reasons;
- the organizers' smoke harness (`qfbench2-smoke --track analysis`).

It needs the organizers' toolkit:

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install "qfbench2-common @ git+https://github.com/Agenthon-2026/Agenthon2026-public.git@v2.6.0#subdirectory=common" pytest
python scripts/local_check.py --image "$IMAGE"
```

The last line prints a table with one row per unit and ends with `PASS` when every unit passes
every check. Answers and logs go to `results/check-<time>/`, which is git-ignored. On Windows the
checks run inside a small Linux image, because the kit's scorer uses Linux-only file calls. Build it
once with `docker build -f scripts/check.Dockerfile -t pluto-t4-check .`, and the script uses it
automatically.

## 5. Run with the model

The agent reads three variables, as on the platform: `MODEL_ENDPOINT` (the server's origin; the
agent adds `/v1/chat/completions`), `MODEL_TOKEN` and `MODEL_NAME`. Put them in a `.env` file,
which is git-ignored. Never commit it.

**Through OpenRouter.** During the competition I tested with OpenRouter's free Nemotron 3 Super
endpoint. Copy the template and add your key:

```bash
cp .env.example .env
# edit .env: set MODEL_TOKEN to your OpenRouter key
```

`.env.example` also sets `PLUTO_EXTRA_BODY={"reasoning": {"enabled": false}}`, because OpenRouter
ignores the `chat_template_kwargs` switch the agent sends to turn the model's thinking off. The free
tier allows about 50 requests a day, so use one sample per batch:

```bash
python scripts/local_check.py --image "$IMAGE" --env-file .env --samples 1
```

That takes about 2 to 3 requests per unit. With `--env-file`, the script lets the container use
the network, streams the replies and does not count the provider's rate-limit refusals against
the agent's request budget.

**Self-hosted.** Any OpenAI-compatible server that serves the public checkpoint
[`nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-FP8`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-FP8)
works, for example vLLM. Follow the model card for serving it. In `.env`, set `MODEL_ENDPOINT` to the
server's origin as the container sees it (with Docker Desktop, `http://host.docker.internal:8000`
reaches a server on your machine's port 8000), set `MODEL_NAME` to the served model name, and remove
the `PLUTO_EXTRA_BODY` line. To match the Final, use the default 5 samples (leave out `--samples`).

Every setting the agent reads is listed in [CONFIGURATION.md](CONFIGURATION.md).

## 6. Run the tests

```bash
python -m pytest -q tests
```

With the kit at `./kit` and the toolkit installed (step 4), this gives **76 passed**. The tests run
the agent on small synthetic units built around the scorer's traps (a missing entity, a post-cutoff
document, a wrong label and so on) and on every public unit. A fake model server (`scripts/fake_house.py`) stands in for the real one and produces good,
garbled, cut-off, slow and failing replies. No network or model is needed. Without `./kit`, the
tests that need the public units are skipped.

On Windows, run the tests inside the checking image from step 4 instead, because the kit's scorer
uses Linux-only file calls. In PowerShell:

```powershell
docker run --rm -v "${PWD}:/repo" -w /repo -e PYTHONPATH=/repo pluto-t4-check python -m pytest -q -p no:cacheprovider tests
```

This also gives 76 passed, in about two and a half minutes.

## 7. What to expect, and what not to

- **No accuracy.** The public units ship without outcomes, so a local run shows that answers are
  admissible, that every claim is valid and how long each unit takes. It does not give a score.
- **Run-to-run variation.** The model's replies vary even with fixed seeds, because a serving stack
  does not guarantee identical output. On the organizers' Development board the very same image
  scored 0.3885 one time and 0.4337 the next. A different provider or serving setup adds more
  variation.
- **The official result** came from the organizers' platform on sealed Final units. It is recorded
  in [RESULTS.md](RESULTS.md), and the image above is exactly what was scored.
