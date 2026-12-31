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
`--beta`, `--temp-k`, `--length`, `--state-file`, `--attn`, `--attn-tau`,
`--prime`, `--probe`, `--dirs`, `--identity-attn`, `--no-identity-guard`,
`--think-budget` (max thinking tokens, default
512 - on a CPU-only machine a reply with 1000+ thinking tokens takes 5+ minutes
at ~3.3 tok/s).

Everything it needs is built on demand: `llama-server` + `llama-cvector-generator`
(only when the binary is missing or older than the sources), the affect table,
the priming exemplars (`data/priming/*.txt`) and the per-emotion direction
vectors for the probe (`directions/<emotion>.gguf`, built with the
cvector-generator the first time `--probe` is on).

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
  prolactin. Emotions set a chemical target (baseline + the emotion -> chemical
  signature table + the precursor/inhibition interactions), and each chemical
  approaches it with its own half-life, so a sustained emotion keeps its
  chemical signature and a fading one releases it.
- **Time scales**: the stimulus pulls an emotion towards itself (a leaking
  tracker, never past the stimulus) with a weight that comes from the time
  since the previous observation (RISE_TAU = 3 s): a message is one event
  (weight 1), a stream of tokens moves the state at the pace of the text, so a
  long generation settles at the level of the signal instead of saturating.
  Each emotion decays with its own half-life; allostasis slowly turns a
  sustained chemical level into the new trait baseline.
- **State rules**: habituation (repeated stimulus reacts less), moodiness
  (charge-scaled noise), emotional memory (strong events stored and ruminated
  later), regard.
- **Regard** (how the user is held, per conversation, persisted in the state):
  - `trust` -1..+1 (trust <-> distrust)
  - `respect` -1..+1 (respect <-> contempt)
  - `affection` -1..+1 (love <-> hate)
  - `fear` -1..+1 (afraid of the user <-> safe with the user)
  - `familiarity` 0..1 (unknown -> intimate), advancing only when the user shares a personal fact or preference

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

Writes float16 `[n_vocab * 21]` (42 bytes per token), it is done automaticly normally.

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
  person and never as an AI. The text is written in the **second person**
  ("You are Sofia Sandoval ..."): a first-person system message is read by the
  model as the *user's* self-description ("the user is Sofia Sandoval"), which
  left the persona unapplied whenever someone asked her what she is.
- The message ends with the stance for that question: she is a person, first
  and last, and answers with who she is instead of arguing the point.
- Temperament traits seed the chemical baselines of the affect engine (written
  into `data/affect_state.json` when the state file is new), so the person's
  cheerfulness / anxiety / warmth matches the emotions.

## Phase 6: deeper engine effects

All of these read the same affect state, none of them adds prompt text.

### 6.1 Probe readout (closed loop)

`--affect-probe SCALE` (needs `--affect-dirs DIR`) reads the residual stream at
`--affect-probe-layer N` (default: two thirds of the depth) for every generated
token, projects it on the per-emotion direction vectors (cosine alignment) and
feeds the result back into the state as `SELF_APPRAISE` (0.30). The model's own
representation moves its mood, which moves its logits.

Build the per-emotion direction vectors (needs a model; the script writes the
contrastive prompt pairs from `data/lexicon.tsv` and drives
`llama-cvector-generator`):

```sh
python scripts/build_directions.py --model models/<model>.gguf --ngl 99
# -> directions/<emotion>.gguf for every emotion (use --emotions joy,sadness to limit)
```

GuiStart does this on demand the first time `--probe` is on (21 model loads, one
per emotion - slow on CPU). The direction is built with `--method mean` (the
mean of the contrastive differences): the `pca` method produced NaN tensors on
some layers, which the probe then read as a stimulus of 1.0. The server also
rejects non-finite vectors and skips non-positive cosines. Measured cosines are
small (0.02-0.05 for a plain sentence, ~0.05-0.1 for a clearly emotional one),
hence the launcher default `--probe 8.0` (a strongly happy prompt lands at
~0.4 joy stimulus).

### 6.2 Emotion-weighted attention

`--affect-attn ALPHA` (default off, GuiStart passes 0.5) adds a bias to the
attention logits: every cached token gets a salience
`s = dot(emotions, stimulus[token])` (0..1), and attention to it is raised by
`ALPHA * s` before the softmax (`--affect-attn-tau N` adds a recency decay in
tokens, `--affect-attn-max N` clamps the bias, default 1.5). An angry model
lingers on hostile words, an affectionate one on warm words. Implemented in the
KQ-mask fill (`llama-kv-cache.cpp`) so it works for the standard attention path
of all architectures in this fork (the DeepSeek V4 sparse-attention mask has its
own fill and is not covered).

### 6.3 KV priming (hidden prefix)

`--affect-prime N` adds the per-emotion exemplar text (`data/priming/<emotion>.txt`,
one public-domain book line each; `--affect-prime-dir`, top `--affect-prime-top`
emotions above `--affect-prime-threshold`, `N` = token budget) to the system
message of the chat request, before the chat template renders it
(`affect_prime_inject` in `post_chat_completions`). The model starts the turn
already in the mood; it is a template-rendered message, never shown in the chat
transcript. (Prepending raw tokens before the template made the model read the
line as the user's words - that is why it goes into the system message.)

### 6.4 Identity guard and self-attention bias

Two engine-level guards so the persona never breaks into "I am an AI / an
assistant / a language model", including inside the thinking:

- `--identity-guard` adds a sampler node (`llama_sampler_init_identity_guard`,
  `llama-sampler.cpp`). It watches the text generated so far; when it ends on a
  self-defining phrase (`I am a/an`, `I'm a/an`, `as a/an`, `being a/an`,
  `I'm just a`, `I am nothing but a`, `I was trained`, `I exist as`, ...) the
  tokens that would complete it as an AI / assistant / model / program / code /
  data / ... are set to `-INFINITY` for the next few words (window of 6, so
  `I am an advanced language model` is caught too). After a negated phrase
  (`I am not a ...`) the words `human`, `person`, `real`, `alive` are blocked as
  well. Words in any other context (`I am a baker`, `the model is`) are
  untouched. The guard also sees the prompt replay, so it is muted for
  non-generated tokens (`llama_sampler_identity_guard_set_update`).
  `IDENTITY_GUARD_DEBUG=1` logs every phrase it catches.
- `--identity-attn ALPHA` (GuiStart default 1.0) reuses the attention-bias path
  of 6.2 for the request's own self-definition: the keys of the system message
  (`[pos, pos + len)` from `message_spans`, found in `launch_slot_with_task`)
  get `+ALPHA` in the KQ mask for the whole request. Unlike the emotion
  salience it does not decay with distance, so the self-definition keeps its
  weight in a long conversation. `IDENTITY_DEBUG=1` logs the span it applied.

What the guard cannot do: it only blocks wording, it does not change what the
model believes. With a first-person identity prompt the model happily routed
around it ("an advanced large multimodal model", "an anthropomorphic bird" -
it grabbed the budgies from her pets) because it did not consider the persona
its own. The persona has to come from the identity message (see "Human
identity"); the guard then acts as the net for the remaining slips.

### Dropped: forward-pass steering

The earlier `llama_set_adapter_cvec` steering (blending the per-emotion vectors
into the forward pass) was removed: it was invasive, slow and largely redundant
with attention bias + probe readout. The direction vector files and
`llama-cvector-generator` stay, because the probe reads them.

## Server affect API

- The last user message is appraised into the affect state automatically
  (`SOURCE_INPUT`); thinking and answer tokens are appraised by the sampler.
- Final chat responses carry `meta.affect` = `{emotions, chemicals, charge,
  temperature_scale}`.
- `GET /affect` -> `{emotions, chemicals, chemical_baselines, regard, charge,
  temperature, temperature_scale, has_state, last_intent}`. While a request is
  generating the state is published after every token, so the GUI bars follow
  the generation live.
- The prompt is replayed through the sampler chain to rebuild the penalties
  state; the affect sampler is muted while that happens
  (`llama_sampler_affect_set_update`), so prompt tokens are never appraised as
  own text, and resetting a sampler chain does not wipe the affect state.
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

The engine is a fork of llama.cpp and stays under the MIT license in `LICENSE`
(everything derived from it: `src/`, `common/`, `tools/`, `ggml/`, `include/`,
`vendor/`, `gguf-py/`).

`GuiStart.py`, `StartupCode/` (the launcher and the local web GUI) and
`scripts/` (the affect tooling: table builder, sidecar classifier, direction
vectors, identity, chat harness) are original code and are **proprietary, all
rights reserved** - see `LICENSE-PROPRIETARY`. They only start `llama-server`
as a separate process and do not link against the engine, so the two licenses
do not conflict; third-party pieces they import (e.g. `gguf-py`) keep their own
licenses.
