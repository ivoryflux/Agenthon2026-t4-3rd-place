# Results

## Official result

| | |
|---|---|
| Competition | Agenthon 2026 (a NeurIPS 2026 competition), Track 4: Explainability |
| Team | Pluto (solo): S. M. Solaiman Kalam |
| Rank | **3rd of 63 teams** |
| Final score | **0.4768**, on the [official Agenthon leaderboard](https://www.agenthon.net/#leaderboard) |
| Final entry | CodaBench submission 1014761, uploaded 28 October 2026 |
| Image | `ghcr.io/solaimank05/agenthon-pluto-t4@sha256:fc91e4bf987636bcc67c885724e73f495cd66d20d8291f646082738abf529610` |

The Final score combines prediction quality on held-out units with a bonus for the submitted
reasons: score = −0.27 + 1.27 × analysis + 0.25 × reasoning. The organizers ran the Final on sealed
units with their own House model endpoint. I did not see the Final units, my answers to them or
per-unit results.

## Development uploads

Before the Final, each team could upload to a Development board that scored the ten public practice
units. That board shows −0.27 + 1.27 × analysis, without the reasons bonus. On it, an answer equal to
every unit's naive rule (the value carried forward) scores 0.365.

I made 16 Development uploads. Most tested a single change, and from v5 onwards each variant was uploaded
twice, because the same image could score quite differently from run to run. Only the Final code is
in this repository. Earlier versions are described here, not published.

Dates are when each score came back, in Bangladesh time.

| Version | Date (2026) | What changed | Score(s) |
|---|---|---|---|
| v1 | 6 Oct | Model-free answer only: reference values, neutral labels, guessed intervals | 0.3218 |
| v2 | 6 Oct | House model: 3 samples per batch, blend 0.5, intervals widened 2×, width floor | 0.4241 |
| v2-b10 | 6 Oct | v2 with blend 1.0 (the model's point unchanged) | 0.4046 |
| v2-w3 | 6 Oct | v2 with intervals widened 3× | 0.4071 |
| v3 | 7 Oct | v2 plus `submitted_reasons` | 0.4020 |
| v4 | 7 Oct | Scale guard, revision bands from vintage tables, 5 samples, reasons on every unit | 0.4084 |
| v5 | 8 Oct | v4 with better reasons (prediction code unchanged), same image uploaded twice | 0.3885, 0.4337 |
| v6 | 8 Oct | Reasoning written before the numbers in each answer object | 0.4214, 0.4183 |
| v6-w1 | 8 to 10 Oct | v6 with intervals not widened (1×) | 0.4091, 0.3854 |
| **v6-br** | 11 Oct | **v6 with base-rate labels (`PLUTO_BASERATE=on`): the Final image** | **0.4333, 0.4407** |
| v7-tl | 12 Oct | v6-br with the model's low-effort reasoning mode (later code, not in this repository) | 0.4356, 0.4257 |

On 12 October I froze v6-br, the image that had the best pair of Development scores, as my Final
entry. It is the exact image that was later scored in the Final.

## How to read these numbers

- **They are in-sample.** The ten practice units are past events whose outcomes are public, and the
  organizers allowed using those outcomes to make design choices (the "practice-unit exception" in
  [track4-analysis-public issue #24](https://github.com/Agenthon-2026/track4-analysis-public/issues/24)).
  [ARTIFACT_PROVENANCE.md](../ARTIFACT_PROVENANCE.md) records which of my choices these scores
  decided.
- **They are noisy.** The same v5 image scored 0.3885 and then 0.4337, so I treated differences of
  about 0.02 as noise and compared the means of two runs.
- **Reasons do not count here.** The Development board never scored `submitted_reasons`. They count
  only in the Final.
- **The scorer changed.** The organizers updated the Development scorer from version 5.2.2 to 5.3.0
  during the phase.
- **The board was a weak guide.** Because the practice units are past, public events, a model can
  score well on them partly by remembering what happened. My agent tells the model to use only the
  evidence dated on or before each unit's cutoff, so I did not try to chase the board's top scores.
