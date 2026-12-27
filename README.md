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
emotion / chemical / regard bars and controls (reset, inject emotion, appraise
text, set regard).

Useful flags: `--no-gpu` (CPU), `--no-download`, `--no-build`, `--setup-only`,
`--beta`, `--temp-k`, `--length`, `--state-file`.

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
  later), regard (per-user trust, respect, affection, familiarity).
- **Appraisal sources** with weights: INPUT 1.00 (user message tokens),
  CLASSIFIER 0.80, OUTPUT 0.50 (own answer tokens), THOUGHT 0.35 (reasoning
  tokens - self-reflection matters, less than being told), EMPATHY 0.30
  (mirror of the user's emotion), MEMORY 0.25, SELF_APPRAISE 0.30.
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
