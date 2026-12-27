"""Shared paths and constants of the affect engine."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

HF_DEFAULT_REPO = "Jackrong/DeepSeek-V4-Pro-Qwen3.5-9B-MTP-GGUF"

EMOTIONS = [
    "joy", "sadness", "anger", "fear", "anxiety", "disgust", "surprise",
    "curiosity", "excitement", "affection", "gratitude", "pride", "shame",
    "guilt", "hope", "calm", "boredom", "loneliness", "envy", "amusement",
    "embarrassment",
]

CHEMICALS = [
    "dopamine", "serotonin", "noradrenaline", "adrenaline", "cortisol",
    "oxytocin", "endorphin", "gaba", "glutamate", "acetylcholine",
    "testosterone", "melatonin", "vasopressin", "endocannabinoid",
    "dynorphin", "npy", "crh", "adenosine", "orexin", "glucose",
    "cytokines", "bdnf", "histamine", "prolactin",
]


# ----------------------------------------------------------------------------- build
