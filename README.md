# Adamantium

[![CI](https://github.com/simiscoool-afk/adamantium/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/simiscoool-afk/adamantium/actions/workflows/ci.yml?query=branch%3Amain)
[![Release](https://img.shields.io/github/v/release/simiscoool-afk/adamantium?include_prereleases)](https://github.com/simiscoool-afk/adamantium/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

*CI compiles on Linux and Windows and runs `ctest -L cpu -LE avx512` plus the Python suite; the `gpu`-labelled
tests are not run by CI, so that badge is not a claim about a card — see [Measured on Ampere](#measured-on-ampere).*

Adamantium is a local inference engine for the **Qwen3.8-Flash-Next** mixture-of-experts model, built for consumer
NVIDIA cards: Ada Lovelace (RTX 40-series, sm_89) and Ampere (RTX 30-series, sm_86). Experts that do not fit in VRAM
live in system RAM, and optionally on a second GPU used as a peer expert tier, so a large MoE model runs on one
workstation behind an OpenAI- and Anthropic-compatible API.

It is a fork of [Adamant](https://github.com/nixcat-dev/adamant) — the `sm_89` port by
[nixcat-dev](https://github.com/nixcat-dev) — which Adamant built on [Basalt](https://github.com/jesdga95/basalt),
and Basalt on [Strata](https://github.com/Niko1221/Strata). The line above this repository is therefore
**Strata → Basalt → Adamant → Adamantium**: Adamant left Basalt at `d2480d125` (2026-11-08) after 83 of its own
commits, and Adamantium is 330 commits on top of Adamant, carrying every commit Adamant made. [Credits](#credits)
says what that owes, and `git shortlog -sne` reproduces it.

What this fork is for is a position rather than a feature list. Upstream builds for Blackwell-class cards and
publishes RTX 5090 numbers; here the Blackwell-only paths are not carried, and the hardware the tree is checked
against is Ada and Ampere. Whether that ends in a better engine on the cards people own is the open question, and
the [quality gates](docs/precision/quality.md) are how it gets answered rather than this paragraph. Ampere is where
it is used daily: `sm_86` serves the model on an RTX 3080 Ti and a 3060. Every number below says who measured it, on
what card, at what power limit, and whether it has been repeated since.

> **Status: early development.** The Ada port builds and passes its Linux test suite on an RTX 4090 — those are
> [nixcat-dev](https://github.com/nixcat-dev)'s runs, inherited with the Adamant line. This fork has no Ada card, so no
> Ada number here has been repeated since it was written. On Ampere the test suite now runs here (175 of 187, below),
> but numerical quality and headline performance are open gates on **both** architectures: neither has a PPL/KLD run
> against the BF16 reference. Expect breakage; flags, defaults and the pack layout can still change. Linux and Windows
> platform support is retained as a port requirement.

<p align="center"><img src="docs/img/frontend.gif" alt="The web UI while a reply streams" width="720"></p>

## Requirements

- Linux x86-64 with AVX2 (AVX-512 is used when present), or Windows 10 1903+ x64 ([platforms](docs/platforms.md)).
- An NVIDIA Ada Lovelace (compute capability 8.9) or Ampere (8.6) GPU with CUDA 13. Ampere is in scope and now has a
  test record — [175 of 187 checks pass on sm_86](#measured-on-ampere) — but parity, quality and performance there are
  still open. Ada is built and tested upstream, not here.
- CMake 3.24 or newer, GCC 13 or newer (Linux), Python 3.10 or newer, and enough system RAM for the experts that do not
  fit in VRAM.

## Quick start

Prebuilt archives for each release are on [Releases](https://github.com/simiscoool-afk/adamantium/releases) — Linux
`.tar.gz` and Windows `.zip`, built by CI, containing the four binaries. A model pack is not included; download one
below.

To build the current tree:

```sh
git clone https://github.com/simiscoool-afk/adamantium && cd adamantium
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j                  # bin/basalt, bin/basalt-bench, bin/basalt-probe, bin/basalt-vision
pip install -r requirements.txt
hf download jesdga/Qwen3.8-Flash-Next-Basalt Qwen3.8-FN-UD-IQ4_XS.basalt --local-dir models
```

On Windows, add `-G Ninja` — CMake's own default generator there is Visual Studio, and [platforms](docs/platforms.md)
tests Ninja. Either way the binaries land in `bin/`: a multi-config generator used to drop them in `bin/Debug/`, which
put `data/` out of place and left `basalt serve` looking for its Python package one directory too low, and a bare
`cmake --build build` now builds Release instead of Debug.

The build targets sm_89 by default and also builds for sm_86; `-DCMAKE_CUDA_ARCHITECTURES` accepts `86`, `89` or
`86;89`, and anything else is refused. The toolchain and test invocations behind the results below are in
[Ada execution and validation](docs/precision/ada.md), which also lists what is still open on Ampere.

The binary and file-format names stay `basalt` and `.basalt`, and so does everything built on them:
`basalt_config.json`, the command-line flags, the `basalt_*` metric names on `/metrics`, and `basalt.version` in
`/props`. The packs are the same files Basalt reads. Those names are interfaces, not branding — packs already on disk,
scripts already written and dashboards already graphed would all break for a rename nobody asked for. Adamantium is the
project, not a new format.

Put your settings in `basalt_config.json`: the `models` list names the packs, and each entry's own `gpu` and `kv` win
over the top-level `engine` block ([models and the router](docs/configuration/models.md)):

```json
{
  "version": 2,
  "models": [{ "model": "models/Qwen3.8-FN-UD-IQ4_XS.basalt", "gpu": "0,1", "kv": "int8" }],
  "engine": { "expert-cache": "auto", "prefill": "auto", "resident-experts": true },
  "server": { "port": 8080 }
}
```

```sh
bin/basalt serve --config basalt_config.json
```

The server listens on 127.0.0.1. Every setting: [configuration](docs/configuration/index.md). More examples:
[example configurations](docs/configuration/examples.md).

## What the server answers

`/v1/chat/completions` (OpenAI: tools, streaming, images), `/v1/messages` and `/v1/messages/count_tokens`
(Anthropic), `/v1/responses`, and llama.cpp's `/tokenize` and `/detokenize`; plus `/v1/models`, `/health`, `/status`,
`/slots`, `/metrics` — JSON by default, `?format=prometheus` for a scrape — `/api/logs`, `/api/state/stream` and
`/api/logs/stream` (the two Server-Sent Events feeds the web page reads, so its panels cannot disagree with each
other), and the page itself at `/`. Every route, every status and what each one means to a client:
[the HTTP interface](docs/api.md).

Two things worth knowing before you expose it. It binds to localhost and expects to sit behind something you trust;
and it keeps nothing about your requests in memory unless you start it with `--api-monitor`.

## What this fork changes

Upstream builds for Blackwell-class cards — every performance number it publishes is an RTX 5090. This fork takes the
opposite position: Blackwell-only paths are not carried, and the hardware it is checked against is Ampere.

The list below is the short version of [0.3.4](docs/changelog/0.3.4.md), [0.3.5](docs/changelog/0.3.5.md),
[1.0.0-beta](docs/changelog/1.0.0-beta.md) and [1.0.0-beta.2](docs/changelog/1.0.0-beta.2.md), the newest release;
1.0.0-beta was the first on this fork's own number. **The current tree is ahead of it** by whatever
`git log --oneline v1.0.0-beta.2..main` prints, listed in [changelog](docs/changelog/index.md), so a build from
`main` is not exactly what the release archives contain.

**What 1.0.0-beta changed for a caller.** The console page was rebuilt, in three steps so each could be tested:
two Server-Sent Events feeds (`/api/state/stream`, `/api/logs/stream`) sharing one state frame so the panels
cannot disagree with each other, then lifetime counters, then pricing (`POST /api/pricing`,
`POST /api/totals-reset`). Its own page is the account.

**What 1.0.0-beta.2 changed for a caller.** Answers that pointed at the wrong thing now point at the right one: a
wrong HTTP verb says **405** and names the verb the route wants, `max_tokens` refuses a wrong type instead of
silently capping or dropping the connection, a failed swap reports only its failure, and a stop starts no engine
after it. The CLI honours `--seed` and `--temperature`, `/slots` carries the engine's own console tally, `/metrics`
reports clocks and the power limit that explain a slow period, and `convert --dry-run` no longer writes a pack in
the three modes that used to ignore it.

**What a client is told when something goes wrong.** A wrong API key, a refused `Host` or a body the server will not
parse now arrives as *that* answer rather than a generic 500; `content` is a string again, with `null` kept for the one
message OpenAI says means a tool call; the refusals worth retrying say when in `Retry-After` and the ones that will not
change by waiting say nothing; an Anthropic error comes in Anthropic's envelope whether or not the client asked to
stream; and an engine that has died stops blaming your prompt — a closed pipe is a 503 that restarts it, not a 400
about your request. What each status means to a client is a page of its own: [the HTTP interface](docs/api.md).

**Stopping.** A stop that lands while weights are loading ends the server and the engine together (it used to kill the
server alone and leave the engine holding the cards), and a stop that lands mid-reply lets the reply finish first.

**Serving.** llama.cpp's `/tokenize` and `/detokenize`, so a tokenizer can be driven over HTTP; a model that dies on
the way up stops being re-launched by every request that arrives; `--api-key-file FILE` keeps the key out of `ps`; a
base URL ending in `/v1` works with Anthropic clients.

**Taken from newer Basalt, ported rather than merged.** The request monitor at `/api-monitor` and Prometheus text on
`/metrics`. Both are described where they live: [`--api-monitor`](docs/running.md#the-stats-page) and
[the API table](docs/api.md).

**Rules this fork keeps.** [Release numbers](docs/versioning.md) stay on the upstream line the tree is built on, so a
tag here can never collide with one upstream used. Docs are [English only](CONTRIBUTING.md). Interfaces — binaries,
pack format, flags, metric names — are never renamed. And commit history is not rewritten: see
[Credits](#credits).

## Measured on Ampere

This fork's own hardware. CI has no GPU — its test step is `ctest -L cpu`, which leaves 104 `gpu`-labelled tests
unrun — so the suite was run on the serving box directly: an RTX 3080 Ti and a 3060, with the production server holding
most of both cards. **175 of 187 checks passed.** Eleven of the twelve failures are the card being full (`out of memory`
at `cudaMalloc`), and one, `prefill_hc_up_mix_test`, is unexplained and stays open until it can run with a card to
itself. Nothing is claimed as cleared that has not been. Details, including what is still not measured at all, in
[Ada execution and validation](docs/precision/ada.md#the-suite-on-sm_86-first-run).

## Measured on Ada

Inherited measurements: [nixcat-dev](https://github.com/nixcat-dev) took them on an RTX 4090 while building the Adamant
port. This fork has no Ada hardware, so they are quoted rather than repeated, and nothing here says what today's build
does on that card. See [Ada execution and validation](docs/precision/ada.md) for what is verified and where.

Development measurements, not the maintainer's headline runs: one RTX 4090 at a **450 W** power limit, the GSQ-RCO
IQ3_S pack converted with `tools/convert`, int8 KV, expert cache auto — all experts held in 17.4 GiB of VRAM and
29.4 GiB of page-locked RAM, none read from the SSD.

A measured comparison against Strata, across three fixtures and two prompt lengths, is documented in
[the comparison report](docs/benchmarks/strata-comparison.md). [nixcat-dev](https://github.com/nixcat-dev) took it
under the previous name; that page and its results file keep the name the build ran under, because relabelling a
measurement is how a result stops being evidence.

`basalt-bench` fixtures, MTP drafter off → on: conv 115 → 190, struct 116 → 372, prose 116 → 169 tok/s (draft
acceptance 69%, 94%, 60%). The spread is drafting acceptance per content, not engine speed. No accuracy-reducing option
is enabled (`--route-tail-skip`, `--route-prior`, `--relaxed-drafting` are off).

## Models

| | Qwen3.8-Flash-Next |
|---|---|
| Packs | default `Qwen3.8-FN-NVFP4-DQ6_K`, [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) |
| Context | default 8,192; `--max-context` sets it |
| Drafting | MTP drafter in the pack, on; `--spec` default 8 |
| Images | yes |
| Guide | [guide](docs/models/qwen38-flash-next.md) |
| Precision | [precision](docs/precision/qwen38-flash-next.md) |

All models compared: [models](docs/models/index.md).

On Ada the NVFP4 packs run through the integer MMQ path rather than native FP4 tensor instructions, so their numerics
differ from a Blackwell run; the IQ3_S, Q4_K and Q5_K formats use the same kernels. `Qwen3.8-FN-UD-IQ4_XS` — the
prebuilt pack in the quick start — is the recommended starting point on a 24 GB card; the precision numbers above were
measured on the `Qwen3.8-FN-GSQ-RCO-IQ3_S` quant, which is built locally from a GGUF, drafter included
([model file](docs/model-file.md), [precision on Ada](docs/precision/ada.md)).

## Documentation

- **Run:** [running](docs/running.md), [the HTTP interface](docs/api.md), [configuration](docs/configuration/index.md),
  [models and the router](docs/configuration/models.md), [sampling](docs/configuration/sampling.md),
  [image sources](docs/configuration/image-sources.md), [diagnostics](docs/configuration/diagnostics.md),
  [basalt-probe](docs/probe.md), [platforms](docs/platforms.md).
- **Models:** [models](docs/models/index.md), [Flash-Next](docs/models/qwen38-flash-next.md),
  [the `.basalt` file](docs/model-file.md), [file format changes](docs/basalt-file-changelog.md).
- **Quality:** [precision](docs/precision/index.md), [method](docs/precision/quality.md).
- **Build and develop:** [building](docs/building.md), [adding a model](docs/adding-a-model.md), [community runs](docs/community.md),
  [changelog](docs/changelog/index.md), [versioning](docs/versioning.md), [contributing](CONTRIBUTING.md), [security](SECURITY.md).

**Help wanted:** have some spare compute to lend for testing? See [Contributing](CONTRIBUTING.md#other-ways-to-help).
Two cards, any architecture, would close the quality gates that everything else here is waiting on.

## Credits

- [Basalt](https://github.com/jesdga95/basalt), by [Jesús Gulfo](https://github.com/jesdga95): the engine this is
  forked from (MIT). His copyright is the one in [LICENSE](LICENSE); this fork adds to it, it does not replace it.
- [Strata](https://github.com/Niko1221/Strata), by [Niko1221](https://github.com/Niko1221): the project Basalt forks (MIT).
- [Adamant](https://github.com/nixcat-dev/adamant), by [nixcat-dev](https://github.com/nixcat-dev): the Ada port this
  project continues, and where the `sm_89` work comes from. Adamantium is its successor under a new name, not a
  replacement of its authorship.
- Everyone the history names. At `main` on 2026-12-08: **2,973 commits by 174 authors**, of which **313** are
  this line's own — 200 simiscoool-afk, 82 nixcat-dev, 24 `adamantium`, 5 `adamantium-port`, 1 `sim`,
  1 vermont05. Reproduce it with `git shortlog -sne` and
  `git rev-list --count main ^basalt/main`; those numbers are what the commands printed on that date, not a
  figure to keep in sync by hand.
  Every upstream commit is still here under the author who wrote it, and merge commits are kept rather than
  squashed away. GitHub's contributor strip beside this README is generated from that history; nothing here
  rewrites or drops it, because a fork's first debt is to the commits it was built on. The history is also what
  to check rather than the page: `git merge-base --is-ancestor adamant/main HEAD` says it in one command.

  This repository left its fork network on 2026-12-09, so GitHub no longer shows a `forked from` strip above
  it. The reason is search, not lineage: GitHub keeps forks out of its default repository search, so this
  project could not be found by name while it was attached. What the trade costs is the strip and the
  **Sync fork** button; `git fetch adamant` and `git fetch basalt` still work, and the network cannot be
  rejoined.
- [Qwen](https://huggingface.co/Qwen/Qwen3.8-Flash-Next): the model. The packs are under the [Qwen Community License 1.0](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE), not Basalt's MIT license.
- [unsloth](https://huggingface.co/unsloth): the UD and Q8_0 GGUFs the packs are built from.
- IST Austria DAS Lab: the GSQ-RCO quants; please cite [GSQ](https://arxiv.org/abs/2604.18556) and [RCO](https://arxiv.org/abs/2605.00649).
- [NVIDIA](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4): the NVFP4 experts.
- [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp): quantization formats and kernels extracted into `src/` (MIT, see [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES)).

## License

MIT, see [LICENSE](LICENSE).
