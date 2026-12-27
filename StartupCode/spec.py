# Copyright (c) 2026 88923. All rights reserved.
# Proprietary license - see LICENSE-PROPRIETARY. Do not redistribute.
"""Shared paths and constants of the affect engine."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# abliterated ("heretic") finetune of Jackrong/DeepSeek-V4-Pro-Qwen3.5-9B: same Qwen3.5 arch,
# tokenizer and MTP head, no refusal bias. Set --hf-repo Jackrong/DeepSeek-V4-Pro-Qwen3.5-9B-MTP-GGUF
# for the original.
HF_DEFAULT_REPO = "mradermacher/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic-GGUF"
# exact file the launcher looks for in models/; when absent it downloads it even if other
# models are lying around (see StartupCode/model.py)
HF_DEFAULT_FILE = "DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.Q4_K_M.gguf"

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
