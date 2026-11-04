# Method

This file describes what the scored container does, in the order it does it, with the constants
it uses. Everything here refers to the code in `agent/`, which is the code inside the Final image
(see [Verifying the code](#verifying-the-code) below). The agent uses the Python standard library
only and makes no network calls except to the model endpoint the platform provides.

## The task in one paragraph

A Track 4 unit is a folder with a `task.json` (a forecasting question, a table with one row per
entity, a target that is a label, a value or a ranking, and a cutoff date), a `card.toml` (the time
limit) and a `corpus/` of documents, each with a date. For every entity the answer must give a
prediction, a 90% interval and at least one claim citing an exact character span of a document that
entity may cite. The answer can also carry up to three `submitted_reasons`, which a separate grader
reads on held-out units only. Any structural mistake (a missing entity, a label outside the
vocabulary, a citation of a document dated after the cutoff, a malformed reasons block) makes the
whole unit score the minimum. A claim that its cited span does not support costs a share of the
unit's score.

## 1. Read the unit like the scorer does (`agent/unit.py`)

- A document can be cited only if the manifest declares it with `role: corpus`. The manifest itself
  is an index, never a document.
- Any document dated after the cutoff is dropped before anything reads it. The model never sees it.
- An entity may cite a document only if the manifest binds the document to that entity or marks it
  as shared. When there are two manifests, a document must be admitted by both.
- The task table is rebuilt as the scorer builds it (one JSON line per row), so a claim can cite an
  entity's own row with `doc_id: "task"`.
- The time limit is read from `card.toml` (`[agent].timeout_sec`), with 600 seconds as the default.
- Every reader is defensive: a broken file is skipped, never raised.

## 2. Write a model-free answer first (`agent/fallback.py`, `agent/cli.py`)

Before any model call, the agent writes a complete, valid answer. If anything later fails or runs
out of time, this answer is what gets scored. It is built from the task table alone:

- **Reference value per entity.** For a target that is a change (growth, return, revision and so
  on), the row's own lagged change if it has one, otherwise zero. For a target that is a level, the
  row field the task prompt names, else the field whose name best matches the target, else the last
  number printed after the target's name in the entity's own documents.
- **Point.** Regression: the reference value. Classification: the neutral label when the vocabulary
  has one (`no_event`, `inline`, `flat` and similar), else the first label. Ranking: the same
  constant for every row, which expresses no ordering (the scorer rates that exactly 0.5).
- **Interval.** ±10% of a level; the cross-section's typical size for carried changes; a fixed
  guess from the target's units for "no change" points (25 for basis points, 10 for percentages,
  5 otherwise).
- **Measured revision bands** (`agent/vintage.py`). When a row asks for a month's next published
  estimate and the corpus has that series' real-time vintage table, the half-width is 3 × the median
  non-zero revision of the four latest reference months × √(number of monthly releases until the
  resolving date). Releases that revise values unchanged for two or more releases (annual or
  comprehensive updates) are left out.
- **Claims** (`agent/claims.py`). One claim per entity: a word-for-word quote of its own task-table
  row, at most 300 ASCII characters. A verbatim quote of the cited span cannot be judged false.

The answer is checked against my copy of the scorer's structural rules (`agent/validate.py`) and
written atomically as UTF-8 without a BOM. The process always exits 0.

## 3. Ask the House model (`agent/model.py`, `agent/llm.py`)

The organizers' House model is NVIDIA Nemotron 3 Super (120B total, 12B active parameters), reached
through an OpenAI-compatible `POST $MODEL_ENDPOINT/v1/chat/completions`. The rules allow 25 requests
per unit and 4,000 output tokens per request; failed and retried requests count.

**Evidence** (`agent/retrieve.py`). Documents up to 6,000 characters go in whole. Larger ones (an SEC
filing can be a million characters) are cut into passages of about 1,500 characters at sentence
boundaries and ranked with BM25 against the task prompt, the target, the label definitions and the
entity's row. Shared documents get up to 24,000 characters per prompt; each entity's own documents
up to 12,000.

**Batches.** Entities are packed into prompts of at most 60,000 characters and 15 entities. A
ranking unit is always one batch, because the order is relative.

**The prompt.** The system prompt tells the model to use only the evidence given, dated on or before
the cutoff, and never anything it knows from after the cutoff. It sets a five-step method:

1. identify exactly which number the task asks for, and its units;
2. start from a sensible base (the pre-cutoff reference value when one is given);
3. move away from it only as far as specific evidence justifies;
4. mind seasonality;
5. size each interval from how much the quantity typically moves, not from how convincing the
   story is.

Each answer object must start with a short `reasoning` field (at most 45 words: the base value, the
decisive evidence and its direction, and the usual size of such moves) **before** the point and
interval, so the numbers follow from written reasoning. In the Final build
(`PLUTO_BASERATE=on`) classification prompts add one more line: when the evidence does not decide
the label, choose the label that is most common for this kind of event (its base rate), not a
middle label by default.

**Sampling.** Each batch is asked 5 times at temperature 0.5 with a fixed seed per sample
(`17 + 101 × sample + batch`), with the model's thinking mode off. Four requests are kept in reserve
for retries and the reasons call, so the number of samples shrinks if a unit needs more batches.

**Client.** Retries only transient failures (HTTP 408, 409, 425, 429, 5xx, connection errors and
error bodies sent with HTTP 200), with full-jitter exponential backoff (4 s base, 60 s cap) that
honours `Retry-After`. It never retries a request that is itself wrong (400, 404, 422) or refused
(401, 403), and it stops on a used-up daily quota. A hard cap keeps it at or below 25 requests and
4,000 output tokens.

**Reading replies.** Replies are parsed leniently: whole JSON first, then every complete entity
object in a cut-off reply, then field by field when the JSON is broken (most often by unescaped
quotes in the reasoning text). Each value is checked in code. A point more than 20 times larger than
a level reference is a units mistake, not a forecast, and is dropped. When most points in a unit are
20 times smaller than their references, the model answered a change instead of a level, and those
points are dropped too (the labels are kept).

## 4. Combine the samples and the naive value (`agent/model.py`)

- **Aggregate:** the median point, the median lower and upper bounds (widened to cover every sampled
  point), and the majority label.
- **Shrink toward the naive value:** final point = r + 0.5 × (m − r), where m is the model's median
  and r the reference value. This is an equal-weight combination of the naive forecast and the
  model; each one fails in ways the other does not.
- **Widen the interval:** the model's band is widened 2× around m, then extended to cover both the
  final point and r. Language-model "90%" intervals are known to cover far less than 90%.
- **Width floor:** the half-width is never below a quarter of the model-free half-width (or of the
  unit's typical widened model half-width, when that is smaller). A zero-width model band gets the full
  scale, because a zero-width interval pays 20 times any miss.
- **Measured bands win:** when a vintage table gave a measured revision band (step 2), that band
  replaces the model's band.
- **Anything missing** for an entity keeps its model-free value. In a ranking unit, a missing row
  gets the median of the modelled rows rather than the constant.

The combined answer is validated again and replaces the model-free answer only if it passes.

## 5. Add up to three reasons (`agent/reasons.py`)

After the predictions are final, one more request (temperature 0.3, seed 7, at most 2,500 output
tokens, thinking off) shows the model the task, the submitted answers and the evidence, and asks for
five candidate reasons. Each has a premise quoted from a document, a mechanism and what it implies
for the answers. The prompt asks the model to cover the factors the task statement names first, to
prefer reasons that drive several entities or separate them, and to support the submitted answers,
never argue against them.

Each candidate is then checked in code:

- the premise must be found in a document the unit may cite (ignoring case, punctuation and
  spacing); the premise written is the document's own text at that spot, so it is always a verbatim
  quote, and its citation is the surrounding paragraph (at most 1,500 characters);
- the mechanism and implication are trimmed and checked against a deny list (no file paths, web
  addresses or competition words);
- on a classification unit, a reason whose implication pairs an entity with a label other than the
  one submitted for it is dropped;
- duplicates are dropped, and reasons are kept in order (at most three) only while the grader's
  byte limits hold, with a margin.

The answer with reasons is validated once more and written only if it passes. If anything goes
wrong, the answer without reasons stays.

## Time budget

The unit's time limit is 600 seconds. The agent plans its work to end 75 seconds before the limit
(container start-up counts toward it) and keeps 90 seconds of that for the reasons call. A single
model request may take at most 200 seconds.

## Verifying the code

The scored image is

```
ghcr.io/solaimank05/agenthon-pluto-t4@sha256:fc91e4bf987636bcc67c885724e73f495cd66d20d8291f646082738abf529610
```

Its agent code lives at `/opt/pluto/agent/` (plus the `__pycache__` the build compiles). To compare
it with this repository:

```bash
docker pull ghcr.io/solaimank05/agenthon-pluto-t4@sha256:fc91e4bf987636bcc67c885724e73f495cd66d20d8291f646082738abf529610
docker create --name pluto-final ghcr.io/solaimank05/agenthon-pluto-t4@sha256:fc91e4bf987636bcc67c885724e73f495cd66d20d8291f646082738abf529610
docker cp pluto-final:/opt/pluto/agent ./agent-from-image
docker rm pluto-final
diff -r --exclude=__pycache__ agent agent-from-image && echo "identical"
```

On Windows, after the same `docker create`, `docker cp` and `docker rm` lines, compare in PowerShell.
Every one of the 13 lines should end in `True`:

```powershell
Get-ChildItem agent-from-image -Filter *.py | ForEach-Object { "$($_.Name) $((Get-FileHash $_.FullName).Hash -eq (Get-FileHash "agent/$($_.Name)").Hash)" }
```

I ran this comparison before publishing, reading the image's layers directly, and again on
4 November 2026 with Docker Desktop on Windows, pulling the image anonymously. Both times all 13
files in `agent/` were byte-identical to the image. The image's settings, read from its configuration, are
`PLUTO_BLEND=0.5`, `PLUTO_WIDEN=2.0`, `PLUTO_SAMPLES=5`, `PLUTO_THINKING=off` and
`PLUTO_BASERATE=on`. The last one comes from the build argument `--build-arg PLUTO_BASERATE=on`;
the other four are the `Dockerfile` defaults.

[SHA256SUMS](SHA256SUMS) lists the SHA-256 of every code and configuration file in this repository
(not the documentation). Check it with `sha256sum -c SHA256SUMS` on Linux, or
`shasum -a 256 -c SHA256SUMS` on macOS.

Two notes on the files:

- The image's `org.opencontainers.image.source` label names `SolaimanK05/agenthon-pluto-t4`, my
  private development repository, where this code was written. This repository publishes the same
  files, unchanged.
- Some comments in the code mention "we" or Track 1. They are left exactly as submitted. Track 1 was
  my earlier entry in another track of the same competition, and some of its tooling (the model
  client's retry logic, the offline testing approach) was reused here.
