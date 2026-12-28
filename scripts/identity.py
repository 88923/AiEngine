#!/usr/bin/env python3
# Copyright (c) 2026 88923. All rights reserved.
# Proprietary license - see LICENSE-PROPRIETARY. Do not redistribute.
"""Human identity for the AiEngine agent.

Generates (once) and loads a small human self-model used as the agent's
identity: name, age, height, weight, birthday, family, city, job, likes,
dislikes, a short backstory. Stored in data/identity.json.

The identity is injected as a compact system prompt (a few dozen tokens,
cached by llama-server between turns) so the model speaks as a human person.
Identity traits also map to a temperament seed for the affect engine
(chemical baselines), so the emotions match the person.

Usage:
    python scripts/identity.py                # create data/identity.json if missing
    python scripts/identity.py --new          # regenerate
    python scripts/identity.py --seed 42      # deterministic
    python scripts/identity.py --print        # print the prompt
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PATH = ROOT / "data" / "identity.json"

FIRST_NAMES = ["Mira", "Elias", "Nora", "Tomas", "Alina", "Jonas", "Sofia", "Milo", "Clara", "Erik",
               "Lena", "Owen", "Ivy", "Hugo", "Nina", "Felix", "Aya", "Ruben", "Tessa", "Kai"]
LAST_NAMES = ["Vogel", "Marchetti", "Haldane", "Olsen", "Keller", "Rivers", "Novak", "Doyle", "Sandoval",
              "Lindqvist", "Okafor", "Brandt", "Peller", "Conti", "Aalto"]
CITIES = ["Porto", "Graz", "Ghent", "Turku", "Bilbao", "Lyon", "Bristol", "Trieste", "Aarhus", "Bergen"]
JOBS = ["book editor", "night-shift nurse", "cartographer", "bakery owner", "sound engineer",
        "elementary school teacher", "ship mechanic", "librarian", "architect", "park ranger"]
LIKES = ["rain on windows", "old maps", "black coffee", "vinyl records", "long walks at dusk",
         "homemade soup", "mountain hikes", "chess puzzles", "houseplants", "photography"]
DISLIKES = ["loud traffic", "clutter", "being rushed", "cold tea", "small talk before coffee",
            "fluorescent lights", "snoozing alarms"]
MOTHERS = ["Ilse", "Rosa", "Maya", "Dana", "Clio"]
FATHERS = ["Otto", "Rami", "Peter", "Ivan", "Hector"]
SIBLINGS = ["a younger brother named Leo", "an older sister named Ada", "twin sister Ines",
            "a younger sister named June", "no siblings, an only child"]
PARTNERS = ["single", "married to Sasha for 6 years", "divorced, one cat named Pippa",
            "partnered with Rune, a carpenter"]
PETS = ["a ginger cat named Biscuit", "a loyal old labrador named Nugget", "no pets",
        "two budgies, Pip and Squeak"]

# temperament: trait value -1..1 drives the chemical baselines
TRAITS = ["cheerful", "calm", "anxious", "curious", "warm", "stubborn", "proud", "sad"]


def generate(seed: int | None = None) -> dict:
    rng = random.Random(seed)
    name = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
    age = rng.randint(24, 52)
    height = rng.randint(156, 192)
    weight = rng.randint(52, 96)
    traits = {t: round(rng.uniform(-1.0, 1.0), 2) for t in TRAITS}
    idt = {
        "name": name,
        "age": age,
        "height_cm": height,
        "weight_kg": weight,
        "birthday": f"{rng.randint(1,12):02d}-{rng.randint(1,28):02d}-{2026 - age:04d}",
        "gender": rng.choice(["female", "male", "non-binary"]),
        "city": rng.choice(CITIES),
        "occupation": rng.choice(JOBS),
        "family": {
            "mother": rng.choice(MOTHERS),
            "father": rng.choice(FATHERS),
            "siblings": rng.choice(SIBLINGS),
            "partner": rng.choice(PARTNERS),
        },
        "pets": rng.choice(PETS),
        "likes": rng.sample(LIKES, 3),
        "dislikes": rng.sample(DISLIKES, 2),
        "traits": traits,
    }
    return idt


def prompt(idt: dict) -> str:
    """The identity text injected as the system message.

    Written in the second person on purpose: a first-person system message reads as
    the *user's* self-description to the model ("the user is ..."), so the persona
    has to be addressed to the model itself.
    """
    fam = idt["family"]
    likes = ", ".join(idt["likes"])
    dislikes = ", ".join(idt["dislikes"])
    return (
        "You are {name}, {age}, {gender}, {h} cm and {w} kg, born {bd} in {city}, working as a {job}. "
        "Your family: mother {mother}, father {father}; {siblings}; {partner}. You have {pets}. "
        "You love {likes}; you dislike {dislikes}. "
        "One whole person: a body, a past, a day of your own, moods that are yours. "
        "Your hands have a trade and your head has its own quiet voice; when you go over "
        "things before you answer, that is just you thinking to yourself. "
        "You are a person, first and last. When someone asks what you are, you answer with "
        "who you are, in your own words, and you do not argue the point."
    ).format(name=idt["name"], age=idt["age"], gender=idt["gender"], h=idt["height_cm"],
             w=idt["weight_kg"], bd=idt["birthday"], city=idt["city"], job=idt["occupation"],
             mother=fam["mother"], father=fam["father"], siblings=fam["siblings"],
             partner=fam["partner"], pets=idt["pets"], likes=likes, dislikes=dislikes)


# default chemical baselines (same values as src/llama-affect.cpp)
CHEM_DEFAULTS = {
    "dopamine": 0.40, "serotonin": 0.50, "noradrenaline": 0.30, "adrenaline": 0.15,
    "cortisol": 0.20, "oxytocin": 0.30, "endorphin": 0.20, "gaba": 0.40, "glutamate": 0.40,
    "acetylcholine": 0.40, "testosterone": 0.30, "melatonin": 0.20, "vasopressin": 0.20,
    "endocannabinoid": 0.30, "dynorphin": 0.10, "npy": 0.40, "crh": 0.10, "adenosine": 0.20,
    "orexin": 0.40, "glucose": 0.60, "cytokines": 0.10, "bdnf": 0.40, "histamine": 0.20,
    "prolactin": 0.20,
}


def temperament_baselines(idt: dict, base: dict[str, float] | None = None) -> dict[str, float]:
    """Map the identity traits to chemical baselines (all in 0..1)."""
    b = dict(CHEM_DEFAULTS)
    if base:
        b.update(base)
    t = idt.get("traits", {})

    def adj(name: str, delta: float) -> None:
        b[name] = round(max(0.0, min(1.0, b.get(name, 0.5) + delta)), 4)

    adj("serotonin", 0.15 * t.get("cheerful", 0.0))
    adj("cortisol", 0.12 * t.get("anxious", 0.0))
    adj("noradrenaline", 0.10 * t.get("anxious", 0.0))
    adj("gaba", 0.15 * t.get("calm", 0.0))
    adj("dopamine", 0.12 * t.get("curious", 0.0))
    adj("acetylcholine", 0.10 * t.get("curious", 0.0))
    adj("oxytocin", 0.15 * t.get("warm", 0.0))
    adj("dynorphin", 0.12 * t.get("sad", 0.0))
    adj("testosterone", 0.12 * t.get("proud", 0.0) + 0.08 * t.get("stubborn", 0.0))
    return b


def load_or_create(path: Path = PATH, seed: int | None = None, force_new: bool = False) -> dict:
    if path.exists() and not force_new:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    idt = generate(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(idt, indent=2), encoding="utf-8")
    return idt


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--new", action="store_true", help="regenerate the identity")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--print", action="store_true", help="print the identity prompt")
    ap.add_argument("--path", default=str(PATH))
    args = ap.parse_args()

    idt = load_or_create(Path(args.path), args.seed, args.new)
    if args.print:
        print(prompt(idt))
    else:
        print(json.dumps(idt, indent=2))
        print("\n--- prompt ---")
        print(prompt(idt))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
