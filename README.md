# AiEngine

Personal fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) with an
engine-level affect ("feelings") sampler. No prompt tokens are involved: the
emotion state lives in the sampling chain and biases logits, temperature,
length and (later) the forward pass directly.

This repository is trimmed to one use case: running DeepSeek / Qwen3.5 / Llama
GGUFs locally (12 GB GPU target) with affect modulation.

## Supported architectures

Only these architectures are compiled in:

- `qwen35` - DeepSeek-V4-Pro-Qwen3.5-9B distill and the Qwen3.5 family
- `deepseek4` - DeepSeek V4 / V4-Flash
- `deepseek41` - DeepSeek V4.1
- `llama` - DeepSeek-R1-Distill-Llama-8B and the Llama family
- `clip` - auxiliary vision projectors (mmproj)
- `dflash` - auxiliary draft / MTP models

Everything else was removed (model implementations, backends other than CPU
and CUDA, extra tools, tests, docs, conversion scripts). Everything can be
restored from git history or upstream if needed.

## Quick start (GUI + automatic setup)

```sh
python GuiStart.py
```

`GuiStart.py` builds `llama-server` if it is missing (MSVC + Ninja + CUDA when
available), downloads the model from Hugging Face if `models/` is empty
(`--hf-repo`, `--quant Q4_K_M`), builds the affect table if missing, starts
`llama-server` with the affect flags, and opens a local web GUI with chat,
emotion / chemical / regard bars and controls (reset, inject emotion, set
regard).

The default download is the uncensored build of the target model:
`mradermacher/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic-GGUF`
(an abliterated finetune of `Jackrong/DeepSeek-V4-Pro-Qwen3.5-9B` - same
Qwen3.5 architecture, tokenizer and MTP head, so the affect table and the
steering vectors carry over). Pass
`--hf-repo Jackrong/DeepSeek-V4-Pro-Qwen3.5-9B-MTP-GGUF` for the original
censored build, or `--hf-repo mradermacher/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic-i1-GGUF
--quant IQ4_XS` for the imatrix quants.

Every profile in `models.yaml` points at an uncensored (abliterated) build:

| profile | uncensored source |
|---|---|
| `deepseek-v4-pro-qwen3.5-9b-uncensored` (active) | `mradermacher/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic-GGUF` |
| `deepseek-r1-distill-llama-8b` | `mradermacher/DeepSeek-R1-Distill-Llama-8B-Abliterated-GGUF` |
| `deepseek-v41-flash-distill-qwen-9b` | `mradermacher/DeepSeek-V4.1-Flash-1017-Distill-Qwen-9B-Abliterated-GGUF` |
| `deepseek-v4-flash` (needs ~100 GB+) | `huihui-ai/Huihui-DeepSeek-V4-Flash-abliterated-ds4-GGUF` |
| `deepseek-v4.1-flash` (server class) | `AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF` |

Useful flags: `--no-gpu` (CPU), `--no-download`, `--no-build`, `--setup-only`,
`--beta`, `--temp-k`, `--length`, `--state-file`, `--steer-dir`,
`--steer-scale`, `--probe`.

The launcher is a thin entry point; the implementation lives in
`StartupCode/` (`app.py` orchestration, `build.py`, `model.py`, `tables.py`,
`server.py`, `gui.py`, `spec.py`, `util.py`).

## Build (manual)

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF
cmake --build build --target llama-cli llama-server
```

Binaries: `build/bin/llama-cli.exe`, `build/bin/llama-server.exe`.

## Affect engine

A hybrid state machine inside the sampler.

- **21 emotions** (primary state, 0..1): joy, sadness, anger, fear, anxiety,
  disgust, surprise, curiosity, excitement, affection, gratitude, pride, shame,
  guilt, hope, calm, boredom, loneliness, envy, amusement, embarrassment.
- **24 chemicals** (modulate the emotions and the output): dopamine, serotonin,
  noradrenaline, adrenaline, cortisol, oxytocin, endorphin, GABA, glutamate,
  acetylcholine, testosterone, melatonin, vasopressin, endocannabinoid,
  dynorphin, NPY, CRH, adenosine, orexin, glucose, cytokines, BDNF, histamine,
  prolactin. Emotions release chemicals (emotion -> chemical signature table),
  chemicals interact (precursor chains, buffering, inhibition) and decay.
- **Time scales**: per-token reaction, chemical decay, and allostasis (a
  sustained chemical level slowly becomes the new trait baseline).
- **State rules**: habituation (repeated stimulus reacts less), moodiness
  (charge-scaled noise), emotional memory (strong events stored and ruminated
  later), regard.
- **Regard** (how the user is held, per conversation, persisted in the state):
  - `trust` -1..+1 (trust <-> distrust)
  - `respect` -1..+1 (respect <-> contempt)
  - `affection` -1..+1 (love <-> hate)
  - `fear` -1..+1 (afraid of the user <-> safe with the user)
  - `familiarity` 0..1 (unknown -> intimate)

  Bipolar dims are neutral at 0 and drift back towards it (a week half-life).
  Regard modulates appraisal: trust/respect scale how much the user's words
  land (0.4x..1.6x), affection scales the empathy mirror (0.3x..1.5x), fear
  sharpens the threat channel and muffles the warm one, and words from someone
  loved cut deeper / land warmer than words from someone hated.
- **Appraisal sources** with weights: INPUT 1.00 (user message tokens),
  INTENT 0.90 (what the words mean, see below), CLASSIFIER 0.80, OUTPUT 0.50
  (own answer tokens), THOUGHT 0.35 (reasoning tokens - self-reflection
  matters, less than being told), EMPATHY 0.30 (mirror of the user's emotion),
  SELF_APPRAISE 0.30, MEMORY 0.25.

### Intent (pragmatics), not just words

The token table is literal: "not angry" contains "angry". On top of it the
appraisal reads the message as text:

- **Modifiers**: a negation (`not`, `never`, `don't`, `n't`, `without`, ...)
  kills the next few words (they land at 15%), intensifiers (`very`, `so`,
  `really`, `extremely`, ...) lift them 1.6x, diminishers (`slightly`, `a
  little`, `kinda`, ...) shrink them 0.6x.
- **Emphasis**: exclamation marks and ALL-CAPS raise the whole message (up to
  ~1.7x).
- **Intent rules** (25 speech acts, matched on word boundaries, skipped when
  negated - "no thanks"): praise, gratitude, insult, criticism, apology,
  threat, rejection, comfort, empathy, question, greeting, farewell,
  affection, request, command, disagreement, betrayal, trust, vulnerability,
  good_news, bad_news, frustration, clarification, interest, mockery. Each
  rule carries its own emotion stimulus and regard deltas (a threat makes the
  user frightening, an apology repairs trust, insults drive trust / respect /
  affection towards the negative side).

`llama_affect_state_appraise_text()` (words + modifiers + intent),
`llama_affect_state_appraise_intent()` (intent only, no vocabulary needed),
`llama_affect_classify_intent()` / `llama_affect_intent_name()` (the matched
intents are reported as `last_intent` in `GET /affect` and in the server log).
- **Output effects**: dynamic temperature from charge; emotion-congruent token
  logit bias (`beta * dot(emotions, token_row)`); length control (EOS bias
  from boredom/sadness/anger/anxiety, and a hard cut when charge > 0.85).

The affect state is in `src/llama-affect.h` / `src/llama-affect.cpp`, the
sampler node in `src/llama-sampler.cpp` (`llama_sampler_affect`).

## Building the affect table

Needed once per model (the vocabulary is model specific). The lexicon is
`data/lexicon.tsv` (word -> emotion stimulus values, editable); the emotion /
chemical reference tables are in `data/emotions.tsv`.

```sh
python scripts/build_affect_table.py --model models/<model>.gguf --out models/<model>.affect.bin
```

Writes float16 `[n_vocab * 21]` (42 bytes per token).

## Running with affect

```sh
build/bin/llama-server -m models/<model>.gguf -ngl 99 --ctx-size 8192 \
    --affect-table models/<model>.affect.bin \
    --affect-beta 0.5 --affect-temp 0.5 --affect-gain 1.0 --affect-clamp 1.5 \
    --affect-length 2.0 --affect-state data/affect_state.json
```

Flags:

| flag | meaning |
|---|---|
| `--affect-beta N` | logit bias strength (0.0 = disabled) |
| `--affect-temp N` | charge -> temperature modulation strength |
| `--affect-gain N` | global stimulus gain multiplier |
| `--affect-clamp N` | max absolute logit bias per token |
| `--affect-length N` | emotion -> length control (EOS logit bias strength, 0 = off) |
| `--affect-table PATH` | token affect table (float16 `[n_vocab * 21]`) |
| `--affect-state PATH` | persist the affect state between server runs (JSON) |
| `--no-affect-update` | do not update the state from accepted tokens |

## Human identity

`scripts/identity.py` generates a small human self-model once into
`data/identity.json` (name, age, height, weight, birthday, city, occupation,
family, pets, likes, dislikes, temperament traits). Regenerate with
`python scripts/identity.py --new`.

- The GUI (`GuiStart.py`) sends it as a compact system message (a few dozen
  tokens, cached by llama-server across turns), so the model speaks as that
  person in the first person and never as an AI.
- Temperament traits seed the chemical baselines of the affect engine (written
  into `data/affect_state.json` when the state file is new), so the person's
  cheerfulness / anxiety / warmth matches the emotions.

## Forward-pass steering (Phase 4)

`--affect-steer DIR` loads per-emotion control vectors named `<emotion>.gguf`
(e.g. `joy.gguf`, `sadness.gguf`) from `DIR`. At request start the vectors are
blended by the current emotions (`sum emotion[e] * vec[e] * steer_scale`) and
applied to the context with `llama_set_adapter_cvec`, so the mood also shapes
the model's internal computation, not only the logits.

Generate the vectors (needs a model; builds the contrastive prompt pairs per
emotion from `data/lexicon.tsv` and drives `llama-cvector-generator`):

```sh
python scripts/build_steering.py --model models/<model>.gguf --ngl 99
# -> steering/<emotion>.gguf for every emotion (use --emotions joy,sadness to limit)
```

Or call the tool directly:

```sh
build/bin/llama-cvector-generator -m models/<model>.gguf \
    -o steering/joy.gguf --positive-file joy_pos.txt --negative-file joy_neg.txt
```

## Server affect API

- The last user message is appraised into the affect state automatically
  (`SOURCE_INPUT`); thinking and answer tokens are appraised by the sampler.
- Final chat responses carry `meta.affect` = `{emotions, chemicals, charge,
  temperature_scale}`.
- `GET /affect` -> `{emotions, chemicals, chemical_baselines, regard, charge,
  temperature, temperature_scale, has_state}`.
- `POST /affect` -> `{"action": ...}`:
  - `reset` - emotions 0, chemicals at baseline, regard default
  - `set` - `{emotions?, chemicals?, regard?}`
  - `inject_emotion` - `{emotions: {"joy": 0.5}}` adds (clamped)
  - `inject_chemical` - `{chemicals: {"cortisol": 0.4}}` adds (clamped)
  - `set_regard` - `{regard: {"trust": 0.7}}`
  - `appraise` / `inject_text` - `{text: "..."}` appraises raw text through the
    token affect table (default source CLASSIFIER)

Optional sidecar classifier (`transformers` + a GoEmotions encoder, or the
zero-dependency table fallback):

```sh
python scripts/affect_sidecar.py --text "I am so happy today!"
```

Console chat harness: `python scripts/affect_chat.py --url http://127.0.0.1:8080`

## Usage rules

Personal use only, not intended for upstream. Upstream remote:

```sh
git remote -v   # origin = this fork, upstream = ggml-org/llama.cpp
```

## License

MIT, same as llama.cpp. See `LICENSE`.
