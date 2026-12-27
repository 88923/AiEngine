#!/usr/bin/env python3
"""Build a token affect table for the engine-level affect sampler.

Reads the vocabulary from a GGUF model file and writes a flat binary table of
little-endian float32 triples (valence, arousal, dominance) for every token,
in token order.

The engine (llama_sampler_init_affect / --affect-table) expects exactly
``n_vocab * 3`` float32 values. The table is model-specific because every
model family has its own vocabulary, so re-run this script whenever you switch
models (Qwen3.5 / DeepSeek-V4 / DeepSeek-V4.1 / Llama).

Usage:
    python scripts/build_affect_table.py --model path/to/model.gguf
    python scripts/build_affect_table.py --model model.gguf --out model.affect.bin
    python scripts/build_affect_table.py --model model.gguf --lexicon my_lexicon.tsv

Lexicon file format (TSV, '#' for comments):
    word<TAB>valence<TAB>arousal<TAB>dominance
Values are clamped to [-1, 1]. Entries that do not mention a word keep the
built-in seed value.
"""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "gguf-py"))

import numpy as np  # noqa: E402
from gguf import GGUFReader  # noqa: E402

# Seed lexicon: word -> (valence, arousal, dominance), each in [-1, 1].
# Approximate PAD/VAD-style ratings for common emotion words. Tune with --lexicon.
SEED_LEXICON: dict[str, tuple[float, float, float]] = {
    # positive / high valence
    "joy": (0.9, 0.6, 0.7), "happy": (0.85, 0.55, 0.7), "happiness": (0.9, 0.5, 0.7),
    "glad": (0.8, 0.45, 0.65), "delight": (0.9, 0.6, 0.7), "delighted": (0.9, 0.6, 0.7),
    "excited": (0.8, 0.75, 0.7), "exciting": (0.75, 0.7, 0.6), "enthusiasm": (0.8, 0.7, 0.7),
    "enthusiastic": (0.8, 0.7, 0.7), "love": (0.95, 0.55, 0.5), "loved": (0.9, 0.5, 0.5),
    "lovely": (0.85, 0.4, 0.55), "great": (0.8, 0.45, 0.65), "good": (0.65, 0.3, 0.55),
    "nice": (0.7, 0.3, 0.55), "wonderful": (0.9, 0.5, 0.6), "amazing": (0.85, 0.6, 0.6),
    "awesome": (0.85, 0.6, 0.6), "excellent": (0.8, 0.45, 0.65), "beautiful": (0.85, 0.45, 0.55),
    "warm": (0.65, 0.3, 0.55), "kind": (0.75, 0.25, 0.55), "kindness": (0.8, 0.3, 0.55),
    "thanks": (0.65, 0.3, 0.45), "thank": (0.65, 0.3, 0.45), "grateful": (0.8, 0.35, 0.5),
    "gratitude": (0.8, 0.35, 0.5), "appreciate": (0.7, 0.3, 0.5), "proud": (0.75, 0.55, 0.8),
    "pride": (0.7, 0.5, 0.8), "confident": (0.7, 0.5, 0.8), "confidence": (0.7, 0.45, 0.8),
    "calm": (0.55, -0.4, 0.6), "peace": (0.7, -0.3, 0.55), "peaceful": (0.7, -0.35, 0.55),
    "relaxed": (0.6, -0.4, 0.55), "relief": (0.7, -0.2, 0.55), "relieved": (0.7, -0.2, 0.55),
    "hope": (0.6, 0.35, 0.5), "hopeful": (0.6, 0.4, 0.5), "curious": (0.55, 0.45, 0.55),
    "curiosity": (0.55, 0.45, 0.55), "interested": (0.55, 0.4, 0.55), "interesting": (0.6, 0.45, 0.55),
    "fascinating": (0.7, 0.55, 0.55), "fun": (0.8, 0.65, 0.65), "funny": (0.75, 0.6, 0.6),
    "laugh": (0.8, 0.7, 0.65), "smile": (0.8, 0.45, 0.6), "smiling": (0.8, 0.45, 0.6),
    "friendly": (0.75, 0.35, 0.6), "trust": (0.7, 0.25, 0.55), "trusted": (0.7, 0.25, 0.55),
    "safe": (0.65, -0.1, 0.55), "comfort": (0.7, -0.2, 0.55), "comfortable": (0.65, -0.25, 0.55),
    "cute": (0.75, 0.35, 0.45), "sweet": (0.75, 0.3, 0.5), "success": (0.8, 0.55, 0.8),
    "successful": (0.8, 0.5, 0.8), "win": (0.8, 0.6, 0.8), "winning": (0.8, 0.6, 0.8),
    "celebrate": (0.85, 0.7, 0.75), "congratulations": (0.85, 0.6, 0.6),
    "satisfied": (0.7, 0.2, 0.65), "satisfaction": (0.7, 0.2, 0.65), "pleasure": (0.85, 0.5, 0.6),
    "pleased": (0.75, 0.35, 0.65), "cheerful": (0.8, 0.55, 0.65), "bright": (0.65, 0.35, 0.55),
    "sunshine": (0.75, 0.4, 0.5), "dream": (0.55, 0.3, 0.45), "wow": (0.7, 0.65, 0.5),
    "yay": (0.85, 0.7, 0.55), "yes": (0.5, 0.4, 0.55), "cool": (0.7, 0.45, 0.65),
    # negative / low valence
    "sad": (-0.8, 0.2, 0.25), "sadness": (-0.8, 0.15, 0.25), "unhappy": (-0.8, 0.3, 0.3),
    "cry": (-0.75, 0.55, 0.2), "crying": (-0.75, 0.55, 0.2), "tears": (-0.6, 0.45, 0.2),
    "lonely": (-0.8, 0.25, 0.2), "alone": (-0.55, 0.15, 0.3), "angry": (-0.8, 0.75, 0.55),
    "anger": (-0.8, 0.75, 0.55), "mad": (-0.75, 0.7, 0.5), "furious": (-0.85, 0.85, 0.6),
    "hate": (-0.95, 0.75, 0.55), "hated": (-0.9, 0.65, 0.35), "disgust": (-0.85, 0.55, 0.45),
    "disgusting": (-0.85, 0.6, 0.5), "fear": (-0.75, 0.75, 0.2), "afraid": (-0.75, 0.75, 0.2),
    "scared": (-0.8, 0.8, 0.2), "scary": (-0.6, 0.65, 0.3), "terrible": (-0.85, 0.55, 0.35),
    "horrible": (-0.85, 0.6, 0.35), "awful": (-0.85, 0.5, 0.35), "bad": (-0.65, 0.35, 0.4),
    "worse": (-0.75, 0.45, 0.35), "worst": (-0.85, 0.55, 0.35), "pain": (-0.8, 0.55, 0.25),
    "hurt": (-0.75, 0.55, 0.3), "hurts": (-0.75, 0.55, 0.3), "suffer": (-0.8, 0.6, 0.2),
    "suffering": (-0.85, 0.55, 0.2), "depressed": (-0.85, 0.15, 0.2), "depression": (-0.85, 0.15, 0.2),
    "anxious": (-0.7, 0.65, 0.25), "anxiety": (-0.7, 0.65, 0.25), "worried": (-0.65, 0.55, 0.3),
    "worry": (-0.6, 0.5, 0.3), "stress": (-0.65, 0.6, 0.3), "stressed": (-0.7, 0.65, 0.3),
    "tired": (-0.45, -0.15, 0.3), "exhausted": (-0.6, 0.1, 0.25), "boring": (-0.55, 0.1, 0.35),
    "bored": (-0.5, 0.1, 0.35), "ugly": (-0.7, 0.35, 0.4), "stupid": (-0.65, 0.45, 0.4),
    "wrong": (-0.55, 0.4, 0.4), "fail": (-0.7, 0.45, 0.3), "failed": (-0.75, 0.45, 0.25),
    "failure": (-0.75, 0.45, 0.25), "sorry": (-0.4, 0.35, 0.3), "disappointed": (-0.7, 0.35, 0.3),
    "disappointing": (-0.7, 0.4, 0.3), "frustrated": (-0.65, 0.65, 0.35), "frustrating": (-0.65, 0.65, 0.35),
    "annoyed": (-0.55, 0.55, 0.4), "annoying": (-0.55, 0.55, 0.4), "jealous": (-0.5, 0.5, 0.35),
    "guilty": (-0.6, 0.4, 0.3), "shame": (-0.65, 0.4, 0.25), "ashamed": (-0.65, 0.4, 0.25),
    "embarrassed": (-0.5, 0.55, 0.3), "doubt": (-0.35, 0.35, 0.35), "confused": (-0.25, 0.45, 0.3),
    "confusing": (-0.25, 0.45, 0.3), "difficult": (-0.35, 0.35, 0.4), "hard": (-0.25, 0.3, 0.4),
    "never": (-0.35, 0.3, 0.35), "no": (-0.25, 0.25, 0.4), "stop": (-0.2, 0.35, 0.45),
    "danger": (-0.65, 0.75, 0.25), "dangerous": (-0.65, 0.75, 0.25), "threat": (-0.65, 0.7, 0.35),
    "threatened": (-0.7, 0.75, 0.2), "war": (-0.7, 0.7, 0.35), "death": (-0.85, 0.5, 0.15),
    "die": (-0.8, 0.5, 0.15), "dead": (-0.7, 0.35, 0.2), "kill": (-0.75, 0.75, 0.5),
    "blood": (-0.35, 0.55, 0.4), "violence": (-0.8, 0.7, 0.35), "abuse": (-0.85, 0.65, 0.2),
    "abused": (-0.85, 0.65, 0.2), "cruel": (-0.8, 0.55, 0.45), "evil": (-0.8, 0.55, 0.4),
    "lying": (-0.55, 0.35, 0.4), "lie": (-0.45, 0.3, 0.4), "cheat": (-0.5, 0.4, 0.4),
}

SPACE_MARKERS = ("\u0120", "\u2581")  # GPT-2 'Ġ' and sentencepiece '▁'
PUNCT_STRIP = "\"'`.,!?;:()[]{}<>*_~-\u2014\u2013"


def normalize_token(tok: str) -> str:
    for marker in SPACE_MARKERS:
        tok = tok.replace(marker, " ")
    tok = unicodedata.normalize("NFKC", tok).strip().strip(PUNCT_STRIP)
    return tok.lower()


def lookup_affect(word: str, lexicon: dict[str, tuple[float, float, float]]) -> tuple[float, float, float] | None:
    if not word:
        return None

    if word in lexicon:
        return lexicon[word]

    # simple inflection handling
    for suffix, scale in (("s", 0.9), ("es", 0.9), ("ing", 0.7), ("ed", 0.8), ("ly", 0.7)):
        if word.endswith(suffix) and len(word) > len(suffix) + 2:
            base = word[:-len(suffix)]
            if base in lexicon:
                v, a, d = lexicon[base]
                return (v * scale, a * scale, d * scale)

    # subword piece: match a known prefix (weaker weight)
    if len(word) >= 4:
        for n in (5, 4):
            prefix = word[:n]
            if prefix in lexicon:
                v, a, d = lexicon[prefix]
                return (v * 0.5, a * 0.5, d * 0.5)

    return None


def load_lexicon(path: Path, lexicon: dict[str, tuple[float, float, float]]) -> int:
    n_loaded = 0
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 4:
            parts = line.split()
        if len(parts) < 4:
            raise ValueError(f"bad lexicon line: {raw!r}")
        word = parts[0].strip().lower()
        v, a, d = (max(-1.0, min(1.0, float(x))) for x in parts[1:4])
        lexicon[word] = (v, a, d)
        n_loaded += 1
    return n_loaded


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="path to a GGUF model file")
    ap.add_argument("--out", default=None, help="output binary path (default: <model>.affect.bin)")
    ap.add_argument("--lexicon", default=None, help="optional TSV lexicon to merge into the seed lexicon")
    ap.add_argument("--stats", action="store_true", help="print additional statistics")
    args = ap.parse_args()

    model_path = Path(args.model)
    out_path = Path(args.out) if args.out else model_path.with_suffix(".affect.bin")

    lexicon = dict(SEED_LEXICON)
    n_extra = 0
    if args.lexicon:
        n_extra = load_lexicon(Path(args.lexicon), lexicon)

    reader = GGUFReader(str(model_path))

    tokens_field = reader.get_field("tokenizer.ggml.tokens")
    if tokens_field is None:
        raise SystemExit("error: the model has no tokenizer.ggml.tokens field")

    tokens: list[str] = tokens_field.contents()
    n_vocab = len(tokens)

    table = np.zeros((n_vocab, 3), dtype=np.float32)
    n_matched = 0

    for i, tok in enumerate(tokens):
        word = normalize_token(tok)
        affect = lookup_affect(word, lexicon)
        if affect is not None:
            table[i] = affect
            n_matched += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(table.astype("<f4").tobytes())

    meta = {
        "model": model_path.name,
        "n_vocab": n_vocab,
        "bytes": int(table.nbytes),
        "matched_tokens": n_matched,
        "matched_fraction": round(n_matched / max(1, n_vocab), 4),
        "lexicon_words": len(lexicon),
        "lexicon_extra": n_extra,
    }
    out_path.with_suffix(out_path.suffix + ".json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print(f"wrote {out_path} ({table.nbytes} bytes, n_vocab = {n_vocab})")
    print(f"matched tokens: {n_matched} / {n_vocab} ({100.0 * n_matched / max(1, n_vocab):.2f}%)")
    if args.stats:
        nonzero = np.count_nonzero(np.any(table != 0.0, axis=1))
        print(f"nonzero rows: {nonzero}")
        print(f"mean valence: {float(table[:, 0].mean()):+.4f}")
        print(f"mean arousal: {float(table[:, 1].mean()):+.4f}")
        print(f"mean dominance: {float(table[:, 2].mean()):+.4f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
