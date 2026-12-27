# AiEngine

Personal fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) with an
engine-level affect ("feelings") sampler. No prompt tokens are involved: the
emotion state lives in the sampling chain and biases logits directly.

This repository is trimmed to one use case: running a few DeepSeek / Qwen3.5 /
Llama GGUFs locally (12 GB GPU target) with affect modulation.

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

## Build

Windows (MSVC + Ninja), CPU-only:

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF
cmake --build build --target llama-cli llama-server
```

With CUDA (needs the CUDA toolkit):

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
cmake --build build --target llama-cli llama-server
```

Binaries: `build/bin/llama-cli.exe`, `build/bin/llama-server.exe`.

## Models and profiles

Model profiles are in `models.yaml`. The active profile is the 9B distill:

```sh
build/bin/llama-server -m models/DeepSeek-V4-Pro-Qwen3.5-9B-MTP-Q4_K_M.gguf -ngl 99 --ctx-size 8192
```

For CPU-only runs drop `-ngl 99`.

## Affect sampler

Build a token affect table for the model (needed once per model, since the
vocabulary is model specific):

```sh
python scripts/build_affect_table.py --model models/<model>.gguf --out models/<model>.affect.bin
```

Run with affect enabled:

```sh
build/bin/llama-server -m models/<model>.gguf \
    --affect-beta 0.5 \
    --affect-table models/<model>.affect.bin \
    --affect-valence 0.2 --affect-arousal 0.1 --affect-dominance 0.0
```

Flags:

| flag | meaning |
|---|---|
| `--affect-beta N` | logit bias strength (default 0.0 = disabled) |
| `--affect-table PATH` | token affect table (float32 `[n_vocab * 3]`: valence, arousal, dominance) |
| `--affect-gain N` | state update gain per accepted token |
| `--affect-half-life N` | decay half-life in seconds towards the baseline |
| `--affect-clamp N` | max absolute logit bias per token |
| `--affect-temp N` | arousal -> temperature modulation strength |
| `--affect-valence/arousal/dominance N` | initial state |
| `--no-affect-update` | keep the state fixed |

## Usage rules

Personal use only, not intended for upstream. Upstream remote:

```sh
git remote -v   # origin = this fork, upstream = ggml-org/llama.cpp
```

## License

MIT, same as llama.cpp. See `LICENSE`.
