# Copyright (c) 2026 88923. All rights reserved.
# Proprietary license - see StartupCode/LICENSE. Do not redistribute.
"""On-demand data assets: per-emotion priming texts and probe direction vectors."""

import subprocess
import sys
from pathlib import Path

from .spec import ROOT, EMOTIONS

# Hidden KV priming exemplars (one short line per emotion, from public-domain books).
PRIMING = {
    "joy":           "I am the happiest creature in the world.",
    "sadness":       "'Tis better to have loved and lost than never to have loved at all.",
    "anger":         "I'd strike the sun if it insulted me.",
    "fear":          "The oldest and strongest emotion of mankind is fear, and the oldest and strongest kind of fear is fear of the unknown.",
    "anxiety":       "True! - nervous - very, very dreadfully nervous I had been and am; but why will you say that I am mad?",
    "disgust":       "The horror! The horror!",
    "surprise":      "Curiouser and curiouser!",
    "curiosity":     "It is not down on any map; true places never are.",
    "excitement":    "There she blows!",
    "affection":     "Whatever our souls are made of, his and mine are the same.",
    "gratitude":     "I will honour Christmas in my heart, and try to keep it all the year.",
    "pride":         "I am no bird; and no net ensnares me: I am a free human being with an independent will.",
    "shame":         "O shame! where is thy blush?",
    "guilt":         "Will all great Neptune's ocean wash this blood clean from my hand?",
    "hope":          "If Winter comes, can Spring be far behind?",
    "calm":          "I went to the woods because I wished to live deliberately, to front only the essential facts of life.",
    "boredom":       "Vanity of vanities, saith the Preacher, vanity of vanities; all is vanity.",
    "loneliness":    "From childhood's hour I have not been as others were; I have not seen as others saw.",
    "envy":          "O, beware, my lord, of jealousy; It is the green-eyed monster which doth mock the meat it feeds on.",
    "amusement":     "Why is a raven like a writing-desk?",
    "embarrassment": "I wish I hadn't cried so much!",
}


def ensure_priming(directory: str = "data/priming") -> Path:
    """Write the per-emotion priming texts when they are missing."""
    d = Path(directory)
    if not d.is_absolute():
        d = ROOT / d
    d.mkdir(parents=True, exist_ok=True)
    missing = [e for e in EMOTIONS if e in PRIMING and not (d / (e + ".txt")).exists()]
    for e in missing:
        (d / (e + ".txt")).write_text(PRIMING[e] + "\n", encoding="utf-8")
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
    r = subprocess.run([sys.executable, str(script), "--model", str(model),
                        "--out", str(out), "--ngl", str(ngl)])
    if r.returncode != 0 or not directions_ready(out):
        print("[dirs] WARN: direction vectors incomplete - probe readout stays disabled")
        return None
    return out
