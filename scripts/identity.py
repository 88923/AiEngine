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
    python scripts/identity.py --set name=Sofia --set languages=English,Swedish
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import date, datetime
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

# languages the person is configured to speak and understand; anything else is unknown
DEFAULT_LANGUAGES = ["English"]

INT_FIELDS = {"age", "height_cm", "weight_kg"}
LIST_FIELDS = {"likes", "dislikes", "languages"}
STR_FIELDS = {"name", "gender", "birthday", "city", "occupation", "pets"}
FAMILY_FIELDS = {"mother", "father", "siblings", "partner"}
TOP_FIELDS = INT_FIELDS | LIST_FIELDS | STR_FIELDS | {"family", "traits"}


def age_from_birthday(birthday: str, today: date | None = None) -> int:
    text = str(birthday or "").strip()
    b = None
    for fmt in ("%m-%d-%Y", "%Y-%m-%d"):
        try:
            b = datetime.strptime(text, fmt).date()
            break
        except ValueError:
            pass
    if b is None:
        raise ValueError("birthday must be MM-DD-YYYY or YYYY-MM-DD")
    today = today or date.today()
    age = today.year - b.year - ((today.month, today.day) < (b.month, b.day))
    if age < 0 or age > 150:
        raise ValueError("birthday is out of range")
    return age


def _as_list(value) -> list[str]:
    if isinstance(value, list):
        items = [str(x).strip() for x in value]
    else:
        items = [x.strip() for x in str(value).split(",")]
    return [x for x in items if x]


def _as_int(value, key: str) -> int:
    try:
        n = int(str(value).strip())
    except ValueError:
        raise ValueError("%s must be a number" % key)
    if n <= 0:
        raise ValueError("%s must be positive" % key)
    return n


def apply_field(idt: dict, key: str, value) -> None:
    key = (key or "").strip()
    if key == "birthday":
        text = str(value).strip()
        if not text:
            raise ValueError("birthday must not be empty")
        idt["age"] = age_from_birthday(text)
        idt["birthday"] = text
    elif key in INT_FIELDS:
        idt[key] = _as_int(value, key)
    elif key in LIST_FIELDS:
        items = _as_list(value)
        if not items:
            raise ValueError("%s must not be empty" % key)
        idt[key] = items
    elif key in STR_FIELDS:
        text = str(value).strip()
        if not text:
            raise ValueError("%s must not be empty" % key)
        idt[key] = text
    elif key == "family":
        if not isinstance(value, dict):
            raise ValueError("family must be an object")
        fam = idt.setdefault("family", {})
        for sub, subval in value.items():
            if sub not in FAMILY_FIELDS:
                raise ValueError("unknown family field: %s" % sub)
            fam[sub] = str(subval).strip()
    elif key.startswith("family."):
        sub = key.split(".", 1)[1]
        if sub not in FAMILY_FIELDS:
            raise ValueError("unknown family field: %s" % sub)
        idt.setdefault("family", {})[sub] = str(value).strip()
    elif key == "traits":
        if not isinstance(value, dict):
            raise ValueError("traits must be an object")
        traits = idt.setdefault("traits", {})
        for sub, subval in value.items():
            if sub not in TRAITS:
                raise ValueError("unknown trait: %s" % sub)
            traits[sub] = max(-1.0, min(1.0, float(subval)))
    elif key.startswith("traits."):
        sub = key.split(".", 1)[1]
        if sub not in TRAITS:
            raise ValueError("unknown trait: %s" % sub)
        try:
            val = float(value)
        except ValueError:
            raise ValueError("trait %s must be a number between -1 and 1" % sub)
        idt.setdefault("traits", {})[sub] = max(-1.0, min(1.0, val))
    else:
        raise ValueError("unknown identity field: %s" % (key or "<empty>"))


def update_fields(idt: dict, changes: dict) -> dict:
    """Return a copy of idt with the given field updates applied."""
    new_idt = json.loads(json.dumps(idt))
    if not isinstance(changes, dict):
        raise ValueError("updates must be an object")
    patch = dict(changes)
    # age is derived from birthday, never set by hand when a birthday exists
    if "birthday" in patch or new_idt.get("birthday"):
        patch.pop("age", None)
    for key, value in patch.items():
        apply_field(new_idt, key, value)
    if new_idt.get("birthday"):
        try:
            new_idt["age"] = age_from_birthday(new_idt["birthday"])
        except ValueError:
            if "birthday" in patch:
                raise
    if "languages" in changes or "languages" not in new_idt:
        langs = new_idt.get("languages") or DEFAULT_LANGUAGES
        if not isinstance(langs, list) or not langs:
            raise ValueError("languages must not be empty")
    return new_idt


def save(idt: dict, path: Path = PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(idt, indent=2) + "\n", encoding="utf-8")


def generate(seed: int | None = None) -> dict:
    rng = random.Random(seed)
    name = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
    age_target = rng.randint(24, 52)
    height = rng.randint(156, 192)
    weight = rng.randint(52, 96)
    traits = {t: round(rng.uniform(-1.0, 1.0), 2) for t in TRAITS}
    birthday = "%02d-%02d-%04d" % (rng.randint(1, 12), rng.randint(1, 28), date.today().year - age_target)
    age = age_from_birthday(birthday)
    idt = {
        "name": name,
        "age": age,
        "height_cm": height,
        "weight_kg": weight,
        "birthday": birthday,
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
        "languages": list(DEFAULT_LANGUAGES),
        "traits": traits,
    }
    return idt


def prompt(idt: dict, compact: bool = True) -> str:
    """The identity text injected as the system message.

    Written in the second person on purpose: a first-person system message reads as
    the *user's* self-description to the model ("the user is ..."), so the persona
    has to be addressed to the model itself. Facts only - no slogans: anything
    fancy written here comes straight back out of her mouth.
    """
    fam = idt["family"]
    likes = ", ".join(idt["likes"])
    dislikes = ", ".join(idt["dislikes"])
    langs = [str(x).strip() for x in (idt.get("languages") or DEFAULT_LANGUAGES) if str(x).strip()]
    if not langs:
        langs = list(DEFAULT_LANGUAGES)
    primary = langs[0]
    age_val = idt.get("age", "?")
    if idt.get("birthday"):
        try:
            age_val = age_from_birthday(idt["birthday"])
        except ValueError:
            pass
    if len(langs) == 1:
        language_rule = (
            "You only speak/understand {lang}. Anything else is noise: don't translate or "
            "guess, just say in {lang} you don't understand. Think/talk in {lang}."
        ).format(lang=primary)
    else:
        if len(langs) == 2:
            lang_text = "%s and %s" % (langs[0], langs[1])
        else:
            lang_text = ", ".join(langs[:-1]) + " and " + langs[-1]
        language_rule = (
            "You speak/understand {langs} only. Anything else is noise: don't translate or "
            "guess; say in {primary} you don't understand. Think/reply in {primary} unless "
            "they use another of your languages."
        ).format(langs=lang_text, primary=primary)
    if compact:
        return (
            "You are {name}, {age} {gender}, {job} in {city}; born {bd}, {h}cm/{w}kg. "
            "Mother {mother}, father {father}; siblings {siblings}; partner {partner}; "
            "pets {pets}. Likes: {likes}. Dislikes: {dislikes}. "
            "Talk like a real person: short, plain, own words, 1-2 sentences—never a speech "
            "or assistant voice; answer what they said, don't stonewall with one word or "
            "repeat your last answer. Thinking stays in that same voice. {language_rule}"
        ).format(name=idt["name"], age=age_val, gender=idt["gender"], h=idt["height_cm"],
                 w=idt["weight_kg"], bd=idt["birthday"], city=idt["city"], job=idt["occupation"],
                 mother=fam["mother"], father=fam["father"], siblings=fam["siblings"],
                 partner=fam["partner"], pets=idt["pets"], likes=likes, dislikes=dislikes,
                 language_rule=language_rule)
    return (
        "You are {name}, {age}, {gender}, a {job} in {city}; born {bd}, "
        "{h} cm, {w} kg. Your mother is {mother}, your father {father}; {siblings}; {partner}. "
        "You have {pets}. You like {likes}; you can't stand {dislikes}. "
        "You talk like a real person: short, plain, your own words — usually a sentence or two, "
        "sometimes just a few words, never a speech and never an assistant voice. Answer what "
        "they actually just said; don't stonewall with one word or repeat your last answer. If "
        "they joke or push back, take it and answer it. Whatever thinking you do "
        "before answering stays in your head in that same voice, not a tidy report. {language_rule}"
    ).format(name=idt["name"], age=age_val, gender=idt["gender"], h=idt["height_cm"],
             w=idt["weight_kg"], bd=idt["birthday"], city=idt["city"], job=idt["occupation"],
             mother=fam["mother"], father=fam["father"], siblings=fam["siblings"],
             partner=fam["partner"], pets=idt["pets"], likes=likes, dislikes=dislikes,
             language_rule=language_rule)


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
    save(idt, path)
    return idt


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--new", action="store_true", help="regenerate the identity")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--set", action="append", default=None, metavar="KEY=VALUE",
                    help="set an identity field (repeatable): name=Sofia, languages=English,Swedish, "
                         "family.mother=Ilse, likes=coffee,hikes, traits.cheerful=0.8")
    ap.add_argument("--print", action="store_true", help="print the identity prompt")
    ap.add_argument("--path", default=str(PATH))
    args = ap.parse_args()

    path = Path(args.path)
    idt = load_or_create(path, args.seed, args.new)
    if args.set:
        changes = {}
        for item in args.set:
            if "=" not in item:
                print("error: --set expects KEY=VALUE, got %r" % item, file=sys.stderr)
                return 2
            key, value = item.split("=", 1)
            changes[key.strip()] = value.strip()
        try:
            idt = update_fields(idt, changes)
        except ValueError as e:
            print("error: %s" % e, file=sys.stderr)
            return 2
        save(idt, path)
    if args.print:
        print(prompt(idt))
    else:
        print(json.dumps(idt, indent=2))
        print("\n--- prompt ---")
        print(prompt(idt))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
