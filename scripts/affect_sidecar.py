#!/usr/bin/env python3
"""Sidecar emotion classifier for the AiEngine affect sampler.

Classifies text into the engine's 21 emotions and feeds the result into the
server's affect state via POST /affect.

Two backends:
  model : a small GoEmotions encoder (transformers + torch, optional). The
          28 GoEmotions labels are mapped onto the 21 engine emotions. Used
          automatically when transformers is installed and --backend auto/ model.
  table : fallback with zero dependencies - posts {"action":"appraise","text":...}
          and the server appraises the text through its own token affect
          table (source CLASSIFIER).

Usage:
  python scripts/affect_sidecar.py --text "I am so happy today!"
  python scripts/affect_sidecar.py --text "my dog died" --backend table
  echo "..." | python scripts/affect_sidecar.py --stdin
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request

EMOTIONS = [
    "joy", "sadness", "anger", "fear", "anxiety", "disgust", "surprise",
    "curiosity", "excitement", "affection", "gratitude", "pride", "shame",
    "guilt", "hope", "calm", "boredom", "loneliness", "envy", "amusement",
    "embarrassment",
]

# GoEmotions (28 labels) -> engine emotions
GOEMOTIONS_MAP = {
    "admiration":     {"affection": 0.5, "gratitude": 0.3, "surprise": 0.2},
    "amusement":      {"amusement": 1.0, "joy": 0.5},
    "anger":          {"anger": 1.0},
    "annoyance":      {"anger": 0.5, "disgust": 0.2},
    "approval":       {"pride": 0.4, "joy": 0.3},
    "caring":         {"affection": 0.8},
    "confusion":      {"anxiety": 0.3, "curiosity": 0.3},
    "curiosity":      {"curiosity": 1.0},
    "desire":         {"hope": 0.5, "excitement": 0.4, "affection": 0.3},
    "disappointment": {"sadness": 0.6, "anger": 0.2},
    "disapproval":    {"disgust": 0.4, "anger": 0.3},
    "disgust":        {"disgust": 1.0},
    "embarrassment":  {"embarrassment": 1.0, "shame": 0.5},
    "excitement":     {"excitement": 1.0, "joy": 0.6},
    "fear":           {"fear": 1.0, "anxiety": 0.5},
    "gratitude":      {"gratitude": 1.0, "joy": 0.3},
    "grief":          {"sadness": 1.0},
    "joy":            {"joy": 1.0},
    "love":           {"affection": 1.0, "joy": 0.4},
    "nervousness":    {"anxiety": 1.0, "fear": 0.4},
    "optimism":       {"hope": 1.0, "joy": 0.3},
    "pride":          {"pride": 1.0, "joy": 0.3},
    "realization":    {"surprise": 0.4, "curiosity": 0.3},
    "relief":         {"calm": 0.7, "joy": 0.4},
    "remorse":        {"guilt": 1.0, "shame": 0.5},
    "sadness":        {"sadness": 1.0, "loneliness": 0.3},
    "surprise":       {"surprise": 1.0},
    "neutral":        {},
}

CLASSIFIER_GAIN = 0.8  # matches LLAMA_AFFECT_SOURCE_GAIN[CLASSIFIER]

_PIPE = None


def load_model(model_name: str):
    global _PIPE
    if _PIPE is None:
        from transformers import pipeline  # type: ignore
        _PIPE = pipeline("text-classification", model=model_name, top_k=None)
    return _PIPE


def classify_model(text: str, model_name: str) -> dict[str, float]:
    pipe = load_model(model_name)
    scores = pipe(text)[0]
    if isinstance(scores, dict):
        scores = [scores]
    out = {e: 0.0 for e in EMOTIONS}
    for item in scores:
        label = str(item["label"]).lower().replace("label_", "")
        # j-hartmann style 0..6 labels: map by index
        if label in GOEMOTIONS_MAP:
            mapped = GOEMOTIONS_MAP[label]
        else:
            try:
                idx = int(label)
            except ValueError:
                continue
            mapped = {}
        for emo, w in mapped.items():
            out[emo] = max(out[emo], min(1.0, float(item["score"]) * w * 2.0))
    return out


def post(url: str, payload: dict) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url.rstrip("/") + "/affect", data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60.0) as r:
        return json.loads(r.read().decode("utf-8"))


def feed(text: str, args) -> dict:
    if args.backend == "table":
        return post(args.url, {"action": "appraise", "text": text,
                               "source": 1, "gain": args.gain})
    # model backend
    try:
        emo = classify_model(text, args.model)
    except Exception as e:
        print("[sidecar] model backend unavailable (%s), falling back to table" % e, file=sys.stderr)
        return post(args.url, {"action": "appraise", "text": text, "source": 1, "gain": args.gain})
    stim = {k: round(v * CLASSIFIER_GAIN * args.gain, 4) for k, v in emo.items() if v > 0.01}
    if not stim:
        return {"success": True, "emotions": {}}
    return post(args.url, {"action": "inject_emotion", "emotions": stim})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8080", help="llama-server base URL")
    ap.add_argument("--text", action="append", default=[], help="text to classify (repeatable)")
    ap.add_argument("--stdin", action="store_true", help="read lines from stdin, one message per line")
    ap.add_argument("--backend", choices=["auto", "model", "table"], default="auto")
    ap.add_argument("--model", default="SamLowe/roberta-base-go_emotions",
                    help="Hugging Face emotion classifier (model backend)")
    ap.add_argument("--gain", type=float, default=1.0)
    ap.add_argument("--json", action="store_true", help="print the raw server reply")
    args = ap.parse_args()

    if args.backend == "auto":
        try:
            import transformers  # noqa: F401
            args.backend = "model"
        except Exception:
            args.backend = "table"

    texts = list(args.text)
    if args.stdin:
        texts += [line.strip() for line in sys.stdin if line.strip()]
    if not texts:
        ap.error("give --text or --stdin")

    rc = 0
    for t in texts:
        try:
            reply = feed(t, args)
        except Exception as e:
            print("[sidecar] request failed: %s" % e, file=sys.stderr)
            rc = 1
            continue
        if args.json:
            print(json.dumps(reply, indent=2))
        else:
            emo = reply.get("emotions", {})
            top = sorted(emo.items(), key=lambda kv: -kv[1])[:4]
            print("%-40s -> %s" % (t[:40], ", ".join("%s=%.2f" % (k, v) for k, v in top if v > 0.001)))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
