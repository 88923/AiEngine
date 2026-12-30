# Copyright (c) 2026 88923. All rights reserved.
# Proprietary license - see LICENSE-PROPRIETARY. Do not redistribute.
"""Language-aware data folders (data/en, data/sv, data/multi ...)."""

from __future__ import annotations

import json
from pathlib import Path

from .spec import ROOT

LANG_ALIASES = {
    "en": "en", "english": "en",
    "sv": "sv", "swedish": "sv", "svenska": "sv",
    "multi": "multi", "multilingual": "multi", "multi-language": "multi",
}


def normalize_language(name: str) -> str:
    key = (name or "").strip().lower()
    return LANG_ALIASES.get(key, key or "en")


def language_codes(languages) -> list[str]:
    out: list[str] = []
    for item in languages or []:
        code = normalize_language(str(item))
        if code and code not in out:
            out.append(code)
    return out or ["en"]


def language_key(languages) -> str:
    """Folder under data/: a single language code, or 'multi' for 2+ languages."""
    codes = language_codes(languages)
    if len(codes) == 1:
        return codes[0]
    return "multi"


def identity_languages() -> list[str]:
    path = ROOT / "data" / "identity.json"
    try:
        idt = json.loads(path.read_text(encoding="utf-8"))
        langs = idt.get("languages")
        if isinstance(langs, str):
            return [langs]
        if isinstance(langs, list) and langs:
            return [str(x) for x in langs]
    except Exception:
        pass
    return ["English"]


def _data_root() -> Path:
    return ROOT / "data"


def language_data_dir(languages) -> Path:
    root = _data_root()
    key = language_key(languages)
    candidates = [root / key]
    if key != "multi":
        candidates.append(root / "multi")
    candidates.append(root / "en")
    for cand in candidates:
        if cand.is_dir():
            return cand
    return root


def lexicon_paths(languages) -> list[Path]:
    root = _data_root()
    codes = language_codes(languages)
    key = language_key(languages)
    paths: list[Path] = []
    if key == "multi":
        for code in codes:
            if code != "multi":
                p = root / code / "lexicon.tsv"
                if p.exists():
                    paths.append(p)
        p = root / "multi" / "lexicon.tsv"
        if p.exists():
            paths.append(p)
    else:
        p = root / key / "lexicon.tsv"
        if p.exists():
            paths.append(p)
        else:
            p = root / "en" / "lexicon.tsv"
            if p.exists():
                paths.append(p)
    if not paths:
        legacy = root / "lexicon.tsv"
        if legacy.exists():
            paths.append(legacy)
    return paths


def priming_dir(languages) -> Path:
    root = _data_root()
    key = language_key(languages)
    if key == "multi":
        cand = root / "multi" / "priming"
        if cand.is_dir():
            return cand
    cand = root / key / "priming"
    if cand.is_dir():
        return cand
    for fallback in (root / "en" / "priming", root / "priming"):
        if fallback.is_dir():
            return fallback
    return root / "multi" / "priming"
