#!/usr/bin/env python3
# Copyright (c) 2026 88923. All rights reserved.
# Proprietary license - see LICENSE-PROPRIETARY. Do not redistribute.
"""Generate per-emotion direction vectors for the AiEngine affect probe.

For every engine emotion it builds a contrastive prompt pair file from
data/lexicon.tsv (words scoring high on that emotion) and runs
llama-cvector-generator to produce directions/<emotion>.gguf.

The vectors are consumed by the server's **probe readout**: at every generated
token the residual stream is projected on them (cosine alignment) and the result
feeds the affect state back as SELF_APPRAISE:

    llama-server ... --affect-dirs directions --affect-probe 4.0

(The forward-pass steering these vectors were originally made for was dropped.)

Usage:
    python scripts/build_directions.py --model models/<model>.gguf
    python scripts/build_directions.py --model models/<model>.gguf --emotions joy,sadness,anger
    python scripts/build_directions.py --model models/<model>.gguf --generator build/bin/llama-cvector-generator.exe
    python scripts/build_directions.py --model ... --pairs 6 --method pca --ngl 99
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

EMOTIONS = [
    "joy", "sadness", "anger", "fear", "anxiety", "disgust", "surprise",
    "curiosity", "excitement", "affection", "gratitude", "pride", "shame",
    "guilt", "hope", "calm", "boredom", "loneliness", "envy", "amusement",
    "embarrassment",
]


def load_lexicon(path: Path) -> dict[str, dict[str, float]]:
    """word -> {emotion: value}"""
    lex: dict[str, dict[str, float]] = {}
    if not path.exists():
        return lex
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 2:
            parts = line.split()
        if len(parts) < 2:
            continue
        word = parts[0].strip().lower()
        vec: dict[str, float] = {}
        for item in parts[1:]:
            if "=" in item:
                k, v = item.split("=", 1)
                k = k.strip().lower()
                if k in EMOTIONS:
                    try:
                        vec[k] = float(v)
                    except ValueError:
                        pass
        if vec:
            lex[word] = vec
    return lex


def top_words(lex: dict[str, dict[str, float]], emotion: str, n: int) -> list[str]:
    scored = [(w, v[emotion]) for w, v in lex.items() if emotion in v]
    scored.sort(key=lambda kv: -kv[1])
    return [w for w, val in scored[:n] if val >= 0.4]


def build_pairs(lex: dict[str, dict[str, float]], emotion: str, max_pairs: int) -> list[tuple[str, str]]:
    words = top_words(lex, emotion, max_pairs)
    pairs: list[tuple[str, str]] = []
    for w in words:
        # the same stimulus, felt vs. unmoved: isolates the emotion direction
        pos = f"I notice {w} and it fills me with {emotion}.\\n"
        neg = f"I notice {w} and I stay neutral and unmoved.\\n"
        pairs.append((pos, neg))
    if len(pairs) < 3:
        # fallback generic pairs so the generator has enough samples
        for i, (pos, neg) in enumerate([
            (f"I feel pure {emotion} right now.\\n", "I feel nothing in particular right now.\\n"),
            (f"Everything makes me feel {emotion}.\\n", "Everything leaves me unchanged.\\n"),
            (f"My whole mood is {emotion}.\\n", "My mood is flat and plain.\\n"),
        ]):
            if len(pairs) >= 3:
                break
            pairs.append((pos, neg))
    return pairs


def find_generator(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_absolute():
            p = ROOT / p
        if p.exists():
            return p
        raise SystemExit("generator not found: %s" % p)
    for rel in ("build/bin/llama-cvector-generator.exe", "build/bin/llama-cvector-generator"):
        p = ROOT / rel
        if p.exists():
            return p
    raise SystemExit("llama-cvector-generator not found - build it (cmake --build build --target llama-cvector-generator)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="path to the GGUF model")
    ap.add_argument("--out", default="directions", help="output directory for <emotion>.gguf (default: directions)")
    ap.add_argument("--lexicon", action="append", default=None,
                    help="TSV lexicon file (repeatable; default: language lexicons from identity.json)")
    ap.add_argument("--generator", help="path to llama-cvector-generator")
    ap.add_argument("--emotions", help="comma separated subset (default: all 21)")
    ap.add_argument("--pairs", type=int, default=6, help="max contrastive pairs per emotion (default 6)")
    ap.add_argument("--method", choices=["pca", "mean"], default="mean")
    ap.add_argument("--ngl", type=int, default=0, help="GPU layers for the generator (-ngl)")
    ap.add_argument("--layer-start", type=int, default=1)
    ap.add_argument("--layer-end", type=int, default=0, help="last layer (0 = all)")
    ap.add_argument("--force", action="store_true", help="regenerate even if the .gguf exists")
    ap.add_argument("--dry-run", action="store_true", help="only write the prompt files, do not run")
    args = ap.parse_args()

    model = Path(args.model)
    if not model.is_absolute():
        model = ROOT / model
    if not model.exists():
        raise SystemExit("model not found: %s" % model)

    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts_dir = out_dir / "prompts"
    prompts_dir.mkdir(parents=True, exist_ok=True)

    lex: dict[str, dict[str, float]] = {}
    lex_paths = []
    if args.lexicon:
        for item in args.lexicon:
            p = Path(item)
            lex_paths.append(p if p.is_absolute() else ROOT / p)
    else:
        try:
            from StartupCode import langdata
            # keep contrastive prompts in one language; use the primary identity language
            lex_paths = langdata.lexicon_paths(langdata.identity_languages()[:1])
        except Exception:
            lex_paths = [ROOT / "data" / "lexicon.tsv"]
    for p in lex_paths:
        lex.update(load_lexicon(p))
    emotions = EMOTIONS
    if args.emotions:
        wanted = [e.strip().lower() for e in args.emotions.split(",") if e.strip()]
        unknown = [e for e in wanted if e not in EMOTIONS]
        if unknown:
            raise SystemExit("unknown emotions: %s" % ", ".join(unknown))
        emotions = wanted

    gen = None if args.dry_run else find_generator(args.generator)

    n_ok = 0
    for emotion in emotions:
        out_file = out_dir / (emotion + ".gguf")
        if out_file.exists() and not args.force:
            print("[dirs] %-14s exists, skip" % emotion)
            n_ok += 1
            continue
        pairs = build_pairs(lex, emotion, max(3, args.pairs))
        pos_file = prompts_dir / (emotion + "_pos.txt")
        neg_file = prompts_dir / (emotion + "_neg.txt")
        pos_file.write_text("\n".join(p for p, _ in pairs) + "\n", encoding="utf-8")
        neg_file.write_text("\n".join(n for _, n in pairs) + "\n", encoding="utf-8")

        if args.dry_run:
            print("[dirs] %-14s wrote %d pairs (%s, %s)" % (emotion, len(pairs), pos_file.name, neg_file.name))
            continue

        cmd = [str(gen), "-m", str(model), "-ngl", str(args.ngl), "-o", str(out_file),
               "--positive-file", str(pos_file), "--negative-file", str(neg_file),
               "--method", args.method]
        print("[dirs] %-14s generating %s ..." % (emotion, out_file.name))
        r = subprocess.run(cmd)
        if r.returncode != 0 or not out_file.exists():
            print("[dirs] %-14s FAILED (rc=%d)" % (emotion, r.returncode), file=sys.stderr)
            continue
        n_ok += 1
        print("[dirs] %-14s -> %s" % (emotion, out_file))

    print("[dirs] done: %d / %d vectors in %s" % (n_ok, len(emotions), out_dir))
    if n_ok:
        print("\nuse with: llama-server ... --affect-dirs %s --affect-probe 4.0" % args.out)
    return 0 if n_ok == len(emotions) else 1


if __name__ == "__main__":
    raise SystemExit(main())


