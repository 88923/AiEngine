# Copyright (c) 2026 88923. All rights reserved.
# Proprietary license - see LICENSE-PROPRIETARY. Do not redistribute.
"""On-demand data assets: per-emotion priming texts and probe direction vectors."""

import subprocess
import sys
from pathlib import Path

from .spec import ROOT, EMOTIONS
from .proc import popen
from . import langdata

# Hidden KV priming exemplars (one short line per emotion, from public-domain books).
PRIMING = {
    "joy":           "I feel like I could run all the way home and not get tired.",
    "sadness":       "I keep picking up my phone to tell her something, then I remember I can't.",
    "anger":         "I'm so mad I can barely get the words out.",
    "fear":          "My heart's going hard and I can't make myself look.",
    "anxiety":       "I've checked the door three times already and I still don't feel sure.",
    "disgust":       "The smell hit me before I even walked in. I wanted to turn right back around.",
    "surprise":      "Well, I did not see that coming.",
    "curiosity":     "Wait, how does that actually work? I want to see it.",
    "excitement":    "I can't sit still, I swear.",
    "affection":     "I just want to be near him, that's all.",
    "gratitude":     "Thanks. Really, I mean it.",
    "pride":         "I did that. Me. And I'm not going to pretend I'm not pleased.",
    "shame":         "I wish I could sink through the floor.",
    "guilt":         "I should have called. I know I should have.",
    "hope":          "Maybe it'll work out. It has to, right?",
    "calm":          "Nothing to do right now. The kettle's on, the window's open.",
    "boredom":       "I've read the same page four times. Nothing's sticking.",
    "loneliness":    "The flat's too quiet when she's gone.",
    "envy":          "It's not that I want her life, exactly. I just want that one thing.",
    "amusement":     "I don't know why that was so funny. It really wasn't.",
    "embarrassment": "Oh God, did everyone see that?",
}

PRIMING_SV = {
    "joy":           "Jag är så glad att jag skulle kunna dansa genom hela kvarteret.",
    "sadness":       "Jag sträcker mig efter telefonen för att berätta något för henne, innan jag kommer ihåg.",
    "anger":         "Jag är så förbannad att jag knappt får fram orden.",
    "fear":          "Hjärtat slår hårt och jag kan bara inte titta.",
    "anxiety":       "Jag har kollat dörren tre gånger och är fortfarande inte säker.",
    "disgust":       "Lukten slog emot mig innan jag ens kom in. Jag ville bara vända om.",
    "surprise":      "Ja, det hade jag verkligen inte räknat med.",
    "curiosity":     "Vänta, hur funkar det egentligen? Jag vill se.",
    "excitement":    "Jag kan inte sitta still, ärligt talat.",
    "affection":     "Jag vill bara vara nära honom, det är allt.",
    "gratitude":     "Tack. Jag menar det verkligen.",
    "pride":         "Det var jag som gjorde det. Och jag tänker inte låtsas att jag inte är nöjd.",
    "shame":         "Jag önskar att jag kunde sjunka genom golvet.",
    "guilt":         "Jag borde ha ringt. Jag vet det.",
    "hope":          "Kanske går det vägen. Det måste det väl?",
    "calm":          "Ingenting att göra just nu. Vattnet puttrar, fönstret står öppet.",
    "boredom":       "Jag har läst samma sida fyra gånger. Fastnar ingenting.",
    "loneliness":    "Lägenheten är för tyst när hon är borta.",
    "envy":          "Det är inte så att jag vill ha hennes liv. Jag vill bara ha den där enda saken.",
    "amusement":     "Jag vet inte varför det var så roligt. Det var det egentligen inte.",
    "embarrassment": "Herregud, såg alla det där?",
}

PRIMING_BY_LANG = {
    "en": PRIMING,
    "sv": PRIMING_SV,
}


def ensure_priming(directory: str | Path = "data/priming", language: str = "en") -> Path:
    """Write the per-emotion priming texts when they are missing for this language."""
    d = Path(directory)
    if not d.is_absolute():
        d = ROOT / d
    d.mkdir(parents=True, exist_ok=True)
    priming = PRIMING_BY_LANG.get(language, PRIMING)
    missing = [e for e in EMOTIONS if e in priming and not (d / (e + ".txt")).exists()]
    for e in missing:
        (d / (e + ".txt")).write_text(priming[e] + "\n", encoding="utf-8")
    if missing:
        print("[prime] wrote %d exemplars into %s" % (len(missing), d))
    return d


def directions_ready(directory: Path) -> bool:
    return all((directory / (e + ".gguf")).exists() for e in EMOTIONS)


def ensure_directions(model: Path, args) -> Path | None:
    """Build the per-emotion direction vectors when the probe needs them and they are missing."""
    if getattr(args, "probe", 0.0) <= 0.0 or not getattr(args, "dirs", ""):
        return None
    out = Path(args.dirs)
    if not out.is_absolute():
        out = ROOT / args.dirs
    if directions_ready(out):
        return out
    script = ROOT / "scripts" / "build_directions.py"
    if not script.exists():
        print("[dirs] WARN: %s missing - probe readout stays disabled" % script)
        return None
    if getattr(args, "no_build", False) and not (ROOT / "build" / "bin").exists():
        print("[dirs] WARN: no build to run the generator from - probe readout stays disabled")
        return None
    ngl = 0 if getattr(args, "no_gpu", False) else getattr(args, "ngl", 0)
    print("[dirs] building per-emotion direction vectors in %s (runs the model once per emotion)" % out)
    cmd = [sys.executable, str(script), "--model", str(model),
           "--out", str(out), "--ngl", str(ngl)]
    langs = langdata.identity_languages()
    # direction prompts are one language; use the primary language only
    for lex in langdata.lexicon_paths(langs[:1]):  # first (primary) language
        cmd += ["--lexicon", str(lex)]
    rc = popen(cmd).wait()
    if rc != 0 or not directions_ready(out):
        print("[dirs] WARN: direction vectors incomplete - probe readout stays disabled")
        return None
    return out
