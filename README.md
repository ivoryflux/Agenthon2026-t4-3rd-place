# Pluto: Agenthon 2026 Track 4 (Explainability), 3rd place

<p align="center">
  <a href="https://www.agenthon.net/#leaderboard"><img src="https://img.shields.io/badge/Agenthon_2026_Track_4-3rd_of_63-E5A50A" alt="Agenthon 2026 Track 4: 3rd of 63"></a>
  <a href="https://www.agenthon.net/#leaderboard"><img src="https://img.shields.io/badge/final_score-0.4768-0366D6" alt="Final score 0.4768"></a>
  <a href="https://www.agenthon.net/"><img src="https://img.shields.io/badge/NeurIPS-2026_competition-6F42C1" alt="NeurIPS 2026 competition"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-MIT-yellow" alt="Licence: MIT"></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.13-3776AB?logo=python&amp;logoColor=white" alt="Python 3.13">
  <img src="https://img.shields.io/badge/dependencies-standard_library_only-2EA44F" alt="Standard library only">
  <img src="https://img.shields.io/badge/Docker-linux%2Famd64-2496ED?logo=docker&amp;logoColor=white" alt="Docker linux/amd64">
  <img src="https://img.shields.io/badge/NVIDIA-Nemotron_3_Super-76B900?logo=nvidia&amp;logoColor=white" alt="NVIDIA Nemotron 3 Super">
  <img src="https://img.shields.io/badge/API-OpenAI--compatible-412991" alt="OpenAI-compatible API">
  <img src="https://img.shields.io/badge/retrieval-BM25-F37626" alt="BM25 retrieval">
  <img src="https://img.shields.io/badge/pytest-76_passed-0A9EDC?logo=pytest&amp;logoColor=white" alt="pytest: 76 passed">
  <img src="https://img.shields.io/badge/image-GHCR-181717?logo=github&amp;logoColor=white" alt="GitHub Container Registry">
</p>

**S. M. Solaiman Kalam**, Team Pluto (solo entry)<br>
Islamic University of Technology (IUT), Bangladesh<br>
Email: solaimankalam05@gmail.com<br>
GitHub: [SolaimanK05](https://github.com/SolaimanK05)

**Result:** 3rd of 63 teams in Track 4 (Explainability) of Agenthon 2026, a NeurIPS 2026
competition, with a final score of **0.4768** on the [official leaderboard](https://www.agenthon.net/#leaderboard).
My Final entry is CodaBench submission **1014761**.

This repository is my reproducibility package for that entry. It holds the exact code of the
container that was scored, unchanged, and the documentation needed to build it, run it and check
it.

## What it does

Every Track 4 unit gives a table of entities (companies, Treasury tenors, macro series and so on), a
forecasting question about them, and a frozen corpus of documents dated on or before a cutoff. For
every entity my agent writes a prediction (a label, a value or a ranking score), a 90% interval and
a claim that cites the evidence. For the unit as a whole it adds up to three reasons. The task's
contract is one command, run inside a locked-down container:

```
analyze --task /input/task.json --corpus /input/corpus/ --out /output/answer.json
```

In short, for each unit Pluto:

1. reads the unit the way the scorer does: the manifests, the embargo (no document dated after the
   cutoff is read) and which documents each entity may cite;
2. writes a complete, valid answer **without any model** first, so that a crash or a time-out can
   never leave the unit without an answer;
3. asks the competition's House model (NVIDIA Nemotron 3 Super) five times per batch of entities,
   with the evidence retrieved for each entity, and makes it write its reasoning **before** its
   numbers;
4. takes the median of those replies, pulls it halfway back toward the naive value, widens the
   model's interval (language-model intervals are too narrow), and checks every number;
5. adds up to three reasons whose premises are exact quotes from the corpus, and drops any reason
   that would argue against my own answer.

[METHOD.md](METHOD.md) describes the method in full.

## The scored container

```
ghcr.io/solaimank05/agenthon-pluto-t4@sha256:fc91e4bf987636bcc67c885724e73f495cd66d20d8291f646082738abf529610
```

It is a linux/amd64 image built from the code in this repository with one build argument,
`--build-arg PLUTO_BASERATE=on`. I checked that every Python file of `agent/` inside that image is
byte-identical to this repository ([METHOD.md, "Verifying the code"](METHOD.md#verifying-the-code)),
and [SHA256SUMS](SHA256SUMS) lists the hash of every code file here.

## Repository layout

| Path | What it is |
|---|---|
| `agent/` | the agent: everything that runs inside the container (Python standard library only) |
| `Dockerfile`, `.dockerignore` | the submission image (`python -m agent analyze ...`, user 65534) |
| `scripts/` | my local tools: run and check the agent on the public units, a fake model server for offline tests, image and submission checks |
| `tests/` | offline tests (76 pass), with a fake model server instead of the real one |
| `.env.example` | template for a local model endpoint (copy to `.env`, which git ignores) |
| `METHOD.md` | the method in full, plus how to verify the code against the scored image |
| `ARTIFACT_PROVENANCE.md` | my resource and provenance declaration: model, data, software, AI assistance, and how every setting was chosen |
| `NOTICE.md` | third-party notices |
| `docs/REPRODUCE.md` | step-by-step reproduction |
| `docs/CONFIGURATION.md` | every setting and its value in the Final |
| `docs/RESULTS.md` | the official result and every Development experiment |
| `SHA256SUMS` | SHA-256 of every code file in this repository |

The scripts, all run from the repository root:

| Script | What it does |
|---|---|
| `scripts/local_check.py` | runs the agent, or the image the way the platform runs it, on every public unit and checks each answer with the organizers' own code |
| `scripts/fake_house.py` | a fake OpenAI-compatible model server with good, broken, cut-off, slow and failing replies, for offline tests |
| `scripts/check.Dockerfile` | a Linux image for those checks on Windows (not the submission image) |
| `scripts/summarize_run.py` | prints a per-entity table of model and model-free values from a `local_check.py` run |
| `scripts/check_key.py` | checks the model key in `.env` without printing it |
| `scripts/check_pull.py` | checks that an image can be pulled without credentials, as the organizers pull it |
| `scripts/make_descriptor.py` | writes the submission descriptor for an image digest (needs the organizers' toolkit) |
| `scripts/inspect_zip.py` | checks a packed submission zip the way the organizers' intake does |
| `scripts/bd_time.py` | prints Bangladesh time from the network, for my development journal |

## Quick start

You need Docker and git. This runs the scored image on the kit's worked example unit, without any model
(the agent then writes its model-free answer):

```bash
docker pull ghcr.io/solaimank05/agenthon-pluto-t4@sha256:fc91e4bf987636bcc67c885724e73f495cd66d20d8291f646082738abf529610
git clone https://github.com/Agenthon-2026/track4-analysis-public kit
mkdir -p out && chmod 777 out
docker run --rm --platform linux/amd64 --network none --read-only \
  --tmpfs /tmp:rw,noexec,nosuid,size=64m --user 65534:65534 \
  -v "$PWD/kit/units/t4-EXAMPLE-eps-beat:/input:ro" -v "$PWD/out:/output" \
  ghcr.io/solaimank05/agenthon-pluto-t4@sha256:fc91e4bf987636bcc67c885724e73f495cd66d20d8291f646082738abf529610 \
  analyze --task /input/task.json --corpus /input/corpus/ --out /output/answer.json
cat out/answer.json
```

[docs/REPRODUCE.md](docs/REPRODUCE.md) covers the rest: building the image from source, running it
with a model, checking the answers with the organizers' own code, and running the tests.

## What a local run can and cannot reproduce

A local run reproduces the **method**, not the official score:

- the House model was served by the organizers; outside the competition the same model is
  available through other OpenAI-compatible providers, but serving stacks differ;
- the Final units are sealed and not public; only the practice units are;
- the model's replies vary from run to run. On the Development board the very same image scored
  0.3885 once and 0.4337 the next time.

## Data and licences

- My code is under the MIT licence ([LICENSE](LICENSE)).
- This repository contains no task data, no model weights and no organizer files. The public
  practice units come from the organizers' Track 4 kit under its own licence, and the model is
  used through an API under the NVIDIA Nemotron Open Model License. See [NOTICE.md](NOTICE.md) and
  [ARTIFACT_PROVENANCE.md](ARTIFACT_PROVENANCE.md).

## How I built it

I built Pluto with the help of an AI coding agent (Claude Code, by Anthropic), which drafted most of
the code and documentation under my direction. I set the goals, reviewed the work, ran every
build, test and upload myself and decided what to submit. The declaration in
[ARTIFACT_PROVENANCE.md](ARTIFACT_PROVENANCE.md) gives the details. The only model inside the
submitted container is the competition's House model, called through the organizers' endpoint.

## Contact

S. M. Solaiman Kalam, solaimankalam05@gmail.com
