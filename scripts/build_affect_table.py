#!/usr/bin/env python3
# Copyright (c) 2026 88923. All rights reserved.
# Proprietary license - see LICENSE-PROPRIETARY. Do not redistribute.
"""Build a token affect table for the engine-level affect sampler.

Reads the vocabulary from a GGUF model file and writes a flat binary table of
little-endian float16 values: n_vocab rows of 21 emotions in [0, 1], in token
order.

The engine (llama_sampler_init_affect / --affect-table) expects exactly
``n_vocab * 21`` float16 values (42 bytes per token). The table is
model-specific because every model family has its own vocabulary, so re-run
this script whenever you switch models.

Emotions (in order): joy sadness anger fear anxiety disgust surprise curiosity
excitement affection gratitude pride shame guilt hope calm boredom loneliness
envy amusement embarrassment

Usage:
    python scripts/build_affect_table.py --model path/to/model.gguf
    python scripts/build_affect_table.py --model model.gguf --out model.affect.bin
    python scripts/build_affect_table.py --model model.gguf --lexicon my_lexicon.tsv

Lexicon file format (TSV, '#' for comments):
    word<TAB>emotion=value<TAB>emotion=value ...
Values are clamped to [0, 1]. The default lexicon is data/lexicon.tsv.
"""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "gguf-py"))
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
from gguf import GGUFReader  # noqa: E402

EMOTIONS = [
    "joy", "sadness", "anger", "fear", "anxiety", "disgust", "surprise",
    "curiosity", "excitement", "affection", "gratitude", "pride", "shame",
    "guilt", "hope", "calm", "boredom", "loneliness", "envy", "amusement",
    "embarrassment",
]
EMO_IDX = {name: i for i, name in enumerate(EMOTIONS)}
N_EMO = len(EMOTIONS)

SPACE_MARKERS = ("\u0120", "\u2581")  # GPT-2 'G-dot' and sentencepiece 'block'
PUNCT_STRIP = "\"'`.,!?;:()[]{}<>*_~-\u2014\u2013"


def normalize_token(tok: str) -> str:
    for marker in SPACE_MARKERS:
        tok = tok.replace(marker, " ")
    tok = unicodedata.normalize("NFKC", tok).strip().strip(PUNCT_STRIP)
    return tok.lower()


def parse_lexicon_line(line: str):
    parts = line.split("\t")
    if len(parts) < 2:
        parts = line.split()
    if len(parts) < 2:
        raise ValueError("bad lexicon line: %r" % line)
    word = parts[0].strip().lower()
    vec = np.zeros(N_EMO, dtype=np.float32)
    for item in parts[1:]:
        if "=" not in item:
            continue
        key, val = item.split("=", 1)
        key = key.strip().lower()
        if key not in EMO_IDX:
            raise ValueError("unknown emotion %r in line %r (valid: %s)" % (key, line, " ".join(EMOTIONS)))
        vec[EMO_IDX[key]] = max(0.0, min(1.0, float(val)))
    return word, vec


def load_lexicon(path: Path, lexicon: dict) -> int:
    n_loaded = 0
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        word, vec = parse_lexicon_line(line)
        lexicon[word] = vec
        n_loaded += 1
    return n_loaded


def lookup_affect(word: str, lexicon: dict):
    if not word:
        return None
    if word in lexicon:
        return lexicon[word]

    # simple inflection handling
    for suffix, scale in (("s", 0.9), ("es", 0.9), ("ing", 0.7), ("ed", 0.8), ("ly", 0.7)):
        if word.endswith(suffix) and len(word) > len(suffix) + 2:
            base = word[:-len(suffix)]
            if base in lexicon:
                return lexicon[base] * scale

    # subword piece: match a known prefix (weaker weight)
    if len(word) >= 4:
        for n in (5, 4):
            prefix = word[:n]
            if prefix in lexicon:
                return lexicon[prefix] * 0.5

    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="path to a GGUF model file")
    ap.add_argument("--out", default=None, help="output binary path (default: <model>.affect.bin)")
    ap.add_argument("--lexicon", action="append", default=None,
                    help="extra TSV lexicon merged over the language lexicon (repeatable)")
    ap.add_argument("--language", action="append", default=None,
                    help="language code(s) like en, sv, multi (default: identity.json languages)")
    ap.add_argument("--stats", action="store_true", help="print additional statistics")
    args = ap.parse_args()

    model_path = Path(args.model)
    out_path = Path(args.out) if args.out else model_path.with_suffix(".affect.bin")

    try:
        from StartupCode import langdata
        languages = args.language if args.language else langdata.identity_languages()
        base_paths = langdata.lexicon_paths(languages)
    except Exception:
        base_paths = []
        legacy = REPO_ROOT / "data" / "lexicon.tsv"
        if legacy.exists():
            base_paths = [legacy]

    lexicon: dict = {}
    n_base = 0
    for path in base_paths:
        if path.exists():
            n_base += load_lexicon(path, lexicon)
    n_extra = 0
    for extra in (args.lexicon or []):
        p = Path(extra)
        if p.exists():
            n_extra += load_lexicon(p, lexicon)
    if not lexicon:
        raise SystemExit("no lexicon loaded (expected data/<lang>/lexicon.tsv or --lexicon)")

    reader = GGUFReader(str(model_path))

    tokens_field = reader.get_field("tokenizer.ggml.tokens")
    if tokens_field is None:
        raise SystemExit("error: the model has no tokenizer.ggml.tokens field")

    tokens: list[str] = tokens_field.contents()
    n_vocab = len(tokens)

    table = np.zeros((n_vocab, N_EMO), dtype=np.float16)
    n_matched = 0

    for i, tok in enumerate(tokens):
        word = normalize_token(tok)
        affect = lookup_affect(word, lexicon)
        if affect is not None:
            table[i] = affect.astype(np.float16)
            n_matched += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(table.astype("<f2").tobytes())

    meta = {
        "model": model_path.name,
        "n_vocab": n_vocab,
        "emotions": N_EMO,
        "bytes": int(table.nbytes),
        "matched_tokens": n_matched,
        "matched_fraction": round(n_matched / max(1, n_vocab), 4),
        "lexicon_words": len(lexicon),
        "lexicon_base": n_base,
        "lexicon_extra": n_extra,
    }

    print("wrote %s: %d tokens x %d emotions (float16), %.2f MB, %d tokens matched (%.2f%%), %d lexicon words" % (
        out_path, n_vocab, N_EMO, table.nbytes / 1e6, n_matched, 100.0 * n_matched / max(1, n_vocab), len(lexicon)))
    if args.stats:
        print(json.dumps(meta, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
