# Third-party notices

Everything in this repository was written for this entry and is licensed under the MIT licence
([LICENSE](LICENSE)). The repository includes **no** third-party code, data or model weights. The
components below are used alongside it and stay under their own licences.

## In the submission image

- **Python 3.13 and the `python:3.13-slim` base image.** Python is under the PSF License
  Agreement (version 2). The base image is built on Debian, whose packages carry their own licences
  (mostly GPL, LGPL, BSD and MIT). These come from the official Docker image and are not part of this
  repository. The image adds only the files in `agent/`.

## Used through an API

- **NVIDIA Nemotron 3 Super** (`nvidia/nemotron-3-super-120b-a12b`), the competition's House
  model. It is governed by the
  [NVIDIA Nemotron Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-nemotron-open-model-license/).
  The agent calls it over an OpenAI-compatible API. No weights are included or downloaded.
- **OpenRouter**, used only for my local tests, is governed by OpenRouter's terms of service.

## Fetched separately for local checks and tests (not included)

- **The Track 4 kit**, [Agenthon-2026/track4-analysis-public](https://github.com/Agenthon-2026/track4-analysis-public):
  MIT, with per-file licences in each unit's `manifest.json` overriding that default. The kit's own
  `DATA-LICENSE.md` and `THIRD-PARTY-NOTICES.md` describe the sources of its corpora (for example SEC
  EDGAR, FRED/ALFRED, BEA and the U.S. Treasury) and their terms.
- **`qfbench2-common`**, the organizers' toolkit from
  [Agenthon-2026/Agenthon2026-public](https://github.com/Agenthon-2026/Agenthon2026-public):
  CC BY-NC 4.0. It is installed at the version `scripts/check.Dockerfile` pins (v2.6.0) and is
  needed only by the local checking scripts and `scripts/make_descriptor.py`.
- **Tokenizers of the organizers' NLI judge models**, downloaded by `scripts/check.Dockerfile`
  so the claim checker can count tokens. The tokenizers belong to
  `cross-encoder/nli-deberta-v3-large` (weights Apache-2.0) and
  `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (weights MIT). Only tokenizer files
  are downloaded, never model weights.
- **Python packages** installed for local checks: pytest (MIT), jsonschema (MIT), NumPy
  (BSD-3-Clause), SciPy (BSD-3-Clause), transformers (Apache-2.0), sentencepiece (Apache-2.0) and protobuf
  (BSD-3-Clause).

If you reuse this code with the organizers' data or the Nemotron model, follow their licences as
well as this repository's.
