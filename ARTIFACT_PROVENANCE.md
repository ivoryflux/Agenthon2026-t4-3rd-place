# Artifact provenance

This is my resource and provenance declaration for Team Pluto's Track 4 entry in Agenthon 2026. It
lists every model, dataset, library, service and tool the entry depends on, and records how each
setting in the scored container was chosen, as the organizers asked in the Track 4 thread on
practice units ([track4-analysis-public issue #24](https://github.com/Agenthon-2026/track4-analysis-public/issues/24)).

| | |
|---|---|
| Participant | S. M. Solaiman Kalam (Team Pluto, solo), solaimankalam05@gmail.com |
| Track | Track 4, Explainability (analysis) |
| Final entry | CodaBench submission 1014761, uploaded 28 October 2026 |
| Scored image | `ghcr.io/solaimank05/agenthon-pluto-t4@sha256:fc91e4bf987636bcc67c885724e73f495cd66d20d8291f646082738abf529610` |
| Source | this repository (code byte-identical to the image, see [METHOD.md](METHOD.md#verifying-the-code)) |

## 1. Models

| Model | Where it runs | Version | Licence |
|---|---|---|---|
| NVIDIA Nemotron 3 Super (`nvidia/nemotron-3-super-120b-a12b`), the competition's House model | the organizers' endpoint, reached over the API during scoring | snapshot `rl-030326-fp8` as declared in my submission descriptor; training cutoff not published | [NVIDIA Nemotron Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-nemotron-open-model-license/) |
| The same model through OpenRouter (`nvidia/nemotron-3-super-120b-a12b:free`) | my own local tests only, never in a scored run | OpenRouter's free endpoint | the model licence above, plus OpenRouter's terms of service |

The House model is the only model the container calls. The image holds no model weights and no
other machine-learning model. My local checking image (`scripts/check.Dockerfile`, not the
submission image) downloads only the **tokenizers** of the organizers' two NLI judge models
(`cross-encoder/nli-deberta-v3-large`, Apache-2.0; `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`,
MIT), so the organizers' claim checker can count claim tokens. No judge weights are downloaded.

## 2. Data

- **At run time** the agent reads only what the platform mounts for the unit: `task.json`,
  `card.toml` and the unit's corpus. It drops every document dated after the unit's cutoff before
  reading it, and it has no network access except the House model route. No external data is
  baked into the image.
- **For development** I used the eleven public units of the organizers' Track 4 kit
  ([Agenthon-2026/track4-analysis-public](https://github.com/Agenthon-2026/track4-analysis-public)):
  the worked example `t4-EXAMPLE-eps-beat` and the ten practice units. The kit is MIT-licensed,
  with per-file licences in each unit's manifest overriding that default (see the kit's
  `DATA-LICENSE.md` and `THIRD-PARTY-NOTICES.md`). The public units ship **no outcomes**: locally I
  could check admissibility, claim validity and run time, never accuracy.
- **Not redistributed:** this repository contains no unit, corpus, task file or outcome. The tests
  and the local checker expect the kit to be cloned separately into `./kit`.
- I used no other dataset, and I never looked up, downloaded or used the realised outcome of any
  unit. The only outcome-based information I ever had was the organizers' aggregate Development
  scores, described in section 6.

## 3. Software

| Component | Used for | Version | Licence |
|---|---|---|---|
| Python, `python:3.13-slim` base image (Debian) | the submission image | linux/amd64 manifest `sha256:8fb4cfa1a2616d7b8e0c2175cc6ad68f5729c34ea8488c0b360d2934b7be9024` | PSF License 2.0 (Python); Debian packages under their own licences |
| Python standard library | everything in `agent/` | 3.13 | PSF License 2.0 |
| `qfbench2-common` (the organizers' toolkit) | local checks, building and sealing the submission descriptor | v2.6.0, from the organizers' [hub repository](https://github.com/Agenthon-2026/Agenthon2026-public) | CC BY-NC 4.0 (installed for local use, not redistributed) |
| The kit's scorer code (`qfbench2_track_analysis`, `baselines/guardrails_example/citation_rail.py`) | local checks and tests only, read from `./kit` | scorer 5.3.0, kit commit `72b0b5d` (the last one I tested against) | MIT |
| pytest | tests | 9.1.1 | MIT |
| jsonschema, NumPy, SciPy | the toolkit and the kit's scorer code, in local checks | as installed with the toolkit | MIT; BSD-3-Clause; BSD-3-Clause |
| transformers 5.18.0, sentencepiece 0.2.2, protobuf 7.36.2 | the judge tokenizers in the local checking image | pinned in `scripts/check.Dockerfile` | Apache-2.0; Apache-2.0; BSD-3-Clause |
| Docker with buildx | building and running images | any recent release | Docker Engine and buildx: Apache-2.0 (Docker Desktop has its own terms) |

Nothing is installed into the submission image beyond the base image: the `Dockerfile` only copies
`agent/` and byte-compiles it.

## 4. APIs and hosted services

| Service | Used for |
|---|---|
| The organizers' House model endpoint | every model call in scored runs (Development and Final) |
| OpenRouter | model calls in my local tests only (free tier, about 50 requests a day) |
| GitHub Container Registry | hosting the public submission image |
| CodaBench | uploading submissions and reading Development scores |
| GitHub | source hosting |

## 5. AI assistance

I developed this entry with the help of an AI coding agent, **Claude Code** (by Anthropic), which
drafted most of the code and documentation under my direction. I set the goals, reviewed the work,
ran every build, test and upload myself and made every decision about what to submit. I also used
it to read the competition rules and the organizers' documentation, and to draft this release. No
AI tool other than the competition's House model runs inside the submitted container, and the
coding agent never had access to my Team Key.

## 6. How each setting was chosen

### The rule I followed

The organizers' answers in issue #24 (5 to 10 October 2026) allow three things, and forbid one:

- choosing on **rationale, correctness and resources**, with any outcome comparison recorded here as
  diagnostic only;
- the **practice-unit exception**: "the ten practice units' first-published outcomes may inform
  constants and design choices for every Final task", which covers those ten units only, and whose
  Development scores are therefore in-sample;
- but **not** choosing or keeping anything because of how it scored against outcomes published
  after a Final task's cutoff, other than through that exception.

### The ten practice units (named as the exception)

`t4-auction-btc-202411-us7`, `t4-cotpos-202411-us10`, `t4-cpicomp-202410-us11`,
`t4-credit-event-2023`, `t4-eps-growth-2024Q3-banks`, `t4-eps-yoy-2023Q2-mixed`,
`t4-fomc-curve-20220728`, `t4-fomc-curve-20240918`, `t4-macrorev-20240930-us6`,
`t4-postearn-20240201-megacap`.

### Selection data

My only selection data is the Development board's aggregate score for each upload, which the
organizers computed on these ten practice units (one number per upload; no per-unit results, logs
or outcomes were shown). I made 16 Development uploads between 6 and 12 October 2026, listed in
[docs/RESULTS.md](docs/RESULTS.md). Some of them did decide choices, so I declare those choices
under the practice-unit exception, not as diagnostic only. Every Development score is in-sample for
these ten units, and none of them says how the entry does on held-out tasks.

### How the agent respects each task's cutoff

Inside the container, the agent drops every document dated after the unit's cutoff before reading
it, cites only documents dated on or before the cutoff, and tells the model in every prompt to use
only the evidence it is given and nothing from after the cutoff. It reads no other data. The only
outcome-derived information that shaped the code is the Development scores above.

### Setting by setting

"Exception" marks a choice that a Development comparison decided or confirmed, which I declare under
the practice-unit exception. "Rationale" marks a choice made on reasoning, correctness or resources,
with no score comparison involved.

| Setting (where) | Final value | Basis | What was compared, when, and what I decided |
|---|---|---|---|
| Blend of model and naive value, `PLUTO_BLEND` (`model.py`) | 0.5 | **Exception.** Set first on rationale: equal weights are the standard robust choice for combining forecasts (the "forecast-combination puzzle", Stock & Watson 2004; Blanc & Setzer 2020). | 6 Oct: v2 (0.5) scored 0.4241, v2-b10 (1.0, the model's point unchanged) 0.4046. I kept 0.5. |
| Interval widening, `PLUTO_WIDEN` (`model.py`) | 2.0 | **Exception.** Set first on rationale: language-model "90%" intervals are too narrow (Bahaj et al. 2025; Qin & Andriushchenko 2026). | 6 Oct: v2-w3 (3.0) 0.4071 vs v2 0.4241. 8 to 10 Oct: v6-w1 (1.0) 0.4091 and 0.3854 vs v6 (2.0) 0.4214 and 0.4183. I kept 2.0. |
| Reasoning before the numbers in each answer object (`model.py`, prompt) | on | **Exception.** Rationale: a written reasoning step before the forecast helps language-model forecasting (Halawi et al. 2024; Kim, Muhn & Nikolaev 2024). | 8 Oct: v6 0.4214 and 0.4183 vs v5 (without it) 0.3885 and 0.4337. I adopted it. |
| Base-rate labels, `PLUTO_BASERATE` (`model.py`, prompt; build argument) | on | **Exception.** Rationale: when the evidence does not decide, the most common outcome for that kind of event is the better guess than a middle label. | 10 to 11 Oct: v6-br (on) 0.4333 and 0.4407 vs v6 (off) 0.4214 and 0.4183. I adopted it; this decided the Final image. |
| Model thinking mode, `PLUTO_THINKING` | off | **Exception.** Off from the start on resources: the model's reasoning trace shares the 4,000 output tokens with the JSON answer. | 12 Oct: a low-effort reasoning variant (v7-tl, built from code after the Final commit) scored 0.4356 and 0.4257 vs v6-br 0.4333 and 0.4407. I kept it off. |
| Choice of the Final image among my candidates | v6-br | **Exception.** | 12 Oct: v6-br had the best pair of Development scores (table in [docs/RESULTS.md](docs/RESULTS.md)), so I froze it as the Final entry. |
| Samples per batch, `PLUTO_SAMPLES` | 5 | Rationale and resources: the median of more samples is steadier (Schoenegger et al. 2024), and 5 samples of up to 3 batches fit the request budget. | Raised from 3 in v4 together with several fixes. v4 scored lower than v2 and I kept it anyway, so no score decided it. |
| Temperatures and seeds (`model.py`, `reasons.py`) | 0.5 for forecasts, 0.3 for reasons; seed 17 + 101 × sample + batch, 7 for reasons | Rationale: in my Track 1 entry a constant seed made every sample identical; distinct fixed seeds give runs that can be repeated but still differ between samples. | Not compared. |
| Width floor, `MIN_WIDTH_SHARE` (`model.py`) | 0.25 | Correctness: in local runs on public units (no outcomes) the model sometimes gave its point as both bounds, and a zero-width interval pays 20 times any miss. | Not compared. |
| Scale guard, `SCALE_GAP` (`model.py`) | 20 | Correctness: catches units mistakes (percent vs fraction, thousands vs millions) seen in local runs. | Not compared. |
| Revision bands, `SPREAD`, `RECENT_ROWS` (`vintage.py`) | 3.0, 4 | Rationale: 3 × the median absolute revision is about the 90 to 95% point of a heavy-tailed spread. The band is computed per unit from that unit's own pre-cutoff vintage table. | Not compared. |
| Model-free intervals (`fallback.py`) | ±10% of a level; 25 / 10 / 5 for "no change" points | Plain guesses, stated as such in the code; they matter only when the model gives nothing usable. | Not compared. |
| Retrieval and prompt sizes (`retrieve.py`, `model.py`) | 1,500-character passages, whole documents up to 6,000; 24,000 / 12,000 / 60,000 characters; 15 entities per batch | Resources: a prompt of about 15,000 tokens and a reply well under the 4,000-token cap, inside the time limit. | Not compared. |
| Reasons limits (`reasons.py`) | 5 candidates, at most 3 kept; byte caps 6,000 / 44,000 / 2,900; 1,500-character citations | Correctness: the grader's published limits (6,500 / 46,500 / 3,000 bytes) with a margin. | Reasons are not scored on the Development board, so no score could decide them. |
| Time and request budgets (`cli.py`, `llm.py`, `model.py`) | finish 75 s early, 90 s kept for reasons, 200 s per request; at most 20 of the 25 allowed requests | Resources: the 600-second limit includes container start-up; the rules cap requests per unit. | Not compared. |

The Development scorer changed from version 5.2.2 to 5.3.0 during the phase, and the same image
scored 0.3885 one time and 0.4337 the next. I treated differences of about 0.02 as noise, which is
why each variant was uploaded twice.

### References

- D. Halawi, F. Zhang, C. Yueh-Han, J. Steinhardt. *Approaching Human-Level Forecasting with
  Language Models.* NeurIPS 2024. arXiv:2402.18563.
- P. Schoenegger et al. *Wisdom of the Silicon Crowd: LLM Ensemble Prediction Capabilities Rival
  Human Crowd Accuracy.* Science Advances, 2024.
- A. Kim, M. Muhn, V. Nikolaev. *Financial Statement Analysis with Large Language Models.*
  arXiv:2407.17866, 2024.
- J. H. Stock, M. W. Watson. *Combination Forecasts of Output Growth in a Seven-Country Data Set.*
  Journal of Forecasting, 2004.
- S. M. Blanc, T. Setzer. *Bias-Variance Trade-Off and Shrinkage of Weights in Forecast
  Combination.* Management Science 66(12), 2020. doi:10.1287/mnsc.2019.3476.
- A. Bahaj, H. Rahimi, M. Chetouani, M. Ghogho. *Gauging Overprecision in LLMs: An Empirical
  Study.* arXiv:2504.12098, 2025.
- J. Qin, M. Andriushchenko. *QuantSightBench: Evaluating LLM Quantitative Forecasting with
  Prediction Intervals.* arXiv:2604.15859, 2026.

## 7. What is not in this repository

- Secrets: no Team Key, model token or `.env` file (the `.gitignore` excludes them).
- My private development notes and journal.
- Any organizer file: units, corpora, scorer code or toolkit (fetch them from the organizers'
  repositories).
- My answers to the Final units, which I never saw: the Final ran on the organizers' platform.

## 8. Redistribution

My code is MIT-licensed. Anyone reusing it with the organizers' data or with the Nemotron model must
follow those components' own licences (section 1, section 2 and [NOTICE.md](NOTICE.md)).
