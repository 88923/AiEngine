#include "llama-affect.h"

#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

// Default tables. All values are editable; data/emotions.tsv is the readable copy.
// Times are in seconds.

const llama_affect_emotion_info LLAMA_AFFECT_EMOTIONS[LLAMA_AFFECT_N_EMOTIONS] = {
    { "joy",            60.0f  },
    { "sadness",       600.0f  },
    { "anger",         180.0f  },
    { "fear",          120.0f  },
    { "anxiety",       300.0f  },
    { "disgust",       240.0f  },
    { "surprise",       20.0f  },
    { "curiosity",      60.0f  },
    { "excitement",     45.0f  },
    { "affection",     600.0f  },
    { "gratitude",     120.0f  },
    { "pride",         180.0f  },
    { "shame",         240.0f  },
    { "guilt",         300.0f  },
    { "hope",          300.0f  },
    { "calm",           60.0f  },
    { "boredom",       120.0f  },
    { "loneliness",    420.0f  },
    { "envy",          300.0f  },
    { "amusement",      30.0f  },
    { "embarrassment",  60.0f  },
};

const llama_affect_chemical_info LLAMA_AFFECT_CHEMICALS[LLAMA_AFFECT_N_CHEMICALS] = {
    { "dopamine",         20.0f,   0.40f },
    { "serotonin",        60.0f,   0.50f },
    { "noradrenaline",    15.0f,   0.30f },
    { "adrenaline",       30.0f,   0.15f },
    { "cortisol",        300.0f,   0.20f },
    { "oxytocin",        120.0f,   0.30f },
    { "endorphin",        30.0f,   0.20f },
    { "gaba",             20.0f,   0.40f },
    { "glutamate",        15.0f,   0.40f },
    { "acetylcholine",    20.0f,   0.40f },
    { "testosterone",    180.0f,   0.30f },
    { "melatonin",       600.0f,   0.20f },
    { "vasopressin",     180.0f,   0.20f },
    { "endocannabinoid",  30.0f,   0.30f },
    { "dynorphin",       120.0f,   0.10f },
    { "npy",             120.0f,   0.40f },
    { "crh",              15.0f,   0.10f },
    { "adenosine",       600.0f,   0.20f },
    { "orexin",           60.0f,   0.40f },
    { "glucose",         600.0f,   0.60f },
    { "cytokines",       300.0f,   0.10f },
    { "bdnf",           3600.0f,   0.40f },
    { "histamine",        60.0f,   0.20f },
    { "prolactin",       120.0f,   0.20f },
};

const float LLAMA_AFFECT_SOURCE_GAIN[LLAMA_AFFECT_SOURCE_COUNT] = {
    /* INPUT         */ 1.00f,
    /* CLASSIFIER    */ 0.80f,
    /* THOUGHT       */ 0.35f,
    /* OUTPUT        */ 0.50f,
    /* EMPATHY       */ 0.30f,
    /* MEMORY        */ 0.25f,
    /* SELF_APPRAISE */ 0.30f,
    /* INTENT        */ 0.90f,
};

// seconds for a stream of tokens to pull an emotion to the level of its stimulus
static const float LLAMA_AFFECT_RISE_TAU = 3.0f;

// meanness: the mean anger+disgust of a message's words (from the token table) above which a
// message aimed at her counts as a slight, however it is worded
static const float LLAMA_AFFECT_MEAN_HOSTILE = 0.25f;

// how long a chemical interaction keeps pushing: a sustained deviation shifts the target of
// the other chemical by rate * this, so the interactions stay bounded like the emotions
static const float LLAMA_AFFECT_INTERACTION_TAU = 10.0f;

const float LLAMA_AFFECT_REGARD_DEFAULT[LLAMA_AFFECT_N_REGARD] = {
    /* TRUST       */  0.00f,
    /* RESPECT     */  0.00f,
    /* AFFECTION   */  0.00f,
    /* FEAR        */  0.00f,
    /* FAMILIARITY */  0.00f,
};

// emotion -> chemical release: + releases the chemical, - suppresses it
struct llama_affect_release {
    int8_t emotion;
    int8_t chemical;
    float  weight;
};

static const llama_affect_release LLAMA_AFFECT_RELEASES[] = {
    { LLAMA_AFFECT_EMO_JOY,            LLAMA_AFFECT_CHEM_DOPAMINE,          0.70f },
    { LLAMA_AFFECT_EMO_JOY,            LLAMA_AFFECT_CHEM_SEROTONIN,         0.50f },
    { LLAMA_AFFECT_EMO_JOY,            LLAMA_AFFECT_CHEM_ENDORPHIN,         0.40f },
    { LLAMA_AFFECT_EMO_JOY,            LLAMA_AFFECT_CHEM_OXYTOCIN,          0.20f },
    { LLAMA_AFFECT_EMO_SADNESS,        LLAMA_AFFECT_CHEM_DYNORPHIN,         0.60f },
    { LLAMA_AFFECT_EMO_SADNESS,        LLAMA_AFFECT_CHEM_CRH,               0.40f },
    { LLAMA_AFFECT_EMO_SADNESS,        LLAMA_AFFECT_CHEM_DOPAMINE,         -0.60f },
    { LLAMA_AFFECT_EMO_SADNESS,        LLAMA_AFFECT_CHEM_SEROTONIN,        -0.40f },
    { LLAMA_AFFECT_EMO_ANGER,          LLAMA_AFFECT_CHEM_NORADRENALINE,     0.80f },
    { LLAMA_AFFECT_EMO_ANGER,          LLAMA_AFFECT_CHEM_DOPAMINE,          0.30f },
    { LLAMA_AFFECT_EMO_ANGER,          LLAMA_AFFECT_CHEM_SEROTONIN,        -0.60f },
    { LLAMA_AFFECT_EMO_ANGER,          LLAMA_AFFECT_CHEM_GABA,             -0.40f },
    { LLAMA_AFFECT_EMO_FEAR,           LLAMA_AFFECT_CHEM_CRH,               0.80f },
    { LLAMA_AFFECT_EMO_FEAR,           LLAMA_AFFECT_CHEM_ADRENALINE,        0.70f },
    { LLAMA_AFFECT_EMO_FEAR,           LLAMA_AFFECT_CHEM_CORTISOL,          0.50f },
    { LLAMA_AFFECT_EMO_FEAR,           LLAMA_AFFECT_CHEM_GABA,             -0.30f },
    { LLAMA_AFFECT_EMO_ANXIETY,        LLAMA_AFFECT_CHEM_CRH,               0.60f },
    { LLAMA_AFFECT_EMO_ANXIETY,        LLAMA_AFFECT_CHEM_CORTISOL,          0.60f },
    { LLAMA_AFFECT_EMO_ANXIETY,        LLAMA_AFFECT_CHEM_NORADRENALINE,     0.40f },
    { LLAMA_AFFECT_EMO_DISGUST,        LLAMA_AFFECT_CHEM_NORADRENALINE,     0.40f },
    { LLAMA_AFFECT_EMO_DISGUST,        LLAMA_AFFECT_CHEM_CORTISOL,          0.30f },
    { LLAMA_AFFECT_EMO_SURPRISE,       LLAMA_AFFECT_CHEM_ADRENALINE,        0.50f },
    { LLAMA_AFFECT_EMO_SURPRISE,       LLAMA_AFFECT_CHEM_NORADRENALINE,     0.40f },
    { LLAMA_AFFECT_EMO_SURPRISE,       LLAMA_AFFECT_CHEM_DOPAMINE,          0.30f },
    { LLAMA_AFFECT_EMO_SURPRISE,       LLAMA_AFFECT_CHEM_ACETYLCHOLINE,     0.30f },
    { LLAMA_AFFECT_EMO_CURIOSITY,      LLAMA_AFFECT_CHEM_DOPAMINE,          0.60f },
    { LLAMA_AFFECT_EMO_CURIOSITY,      LLAMA_AFFECT_CHEM_ACETYLCHOLINE,     0.50f },
    { LLAMA_AFFECT_EMO_CURIOSITY,      LLAMA_AFFECT_CHEM_OREXIN,            0.40f },
    { LLAMA_AFFECT_EMO_EXCITEMENT,     LLAMA_AFFECT_CHEM_DOPAMINE,          0.60f },
    { LLAMA_AFFECT_EMO_EXCITEMENT,     LLAMA_AFFECT_CHEM_ADRENALINE,        0.50f },
    { LLAMA_AFFECT_EMO_EXCITEMENT,     LLAMA_AFFECT_CHEM_NORADRENALINE,     0.50f },
    { LLAMA_AFFECT_EMO_AFFECTION,      LLAMA_AFFECT_CHEM_OXYTOCIN,          0.80f },
    { LLAMA_AFFECT_EMO_AFFECTION,      LLAMA_AFFECT_CHEM_VASOPRESSIN,       0.50f },
    { LLAMA_AFFECT_EMO_AFFECTION,      LLAMA_AFFECT_CHEM_CORTISOL,         -0.40f },
    { LLAMA_AFFECT_EMO_GRATITUDE,      LLAMA_AFFECT_CHEM_OXYTOCIN,          0.50f },
    { LLAMA_AFFECT_EMO_GRATITUDE,      LLAMA_AFFECT_CHEM_SEROTONIN,         0.40f },
    { LLAMA_AFFECT_EMO_GRATITUDE,      LLAMA_AFFECT_CHEM_DOPAMINE,          0.30f },
    { LLAMA_AFFECT_EMO_PRIDE,          LLAMA_AFFECT_CHEM_DOPAMINE,          0.50f },
    { LLAMA_AFFECT_EMO_PRIDE,          LLAMA_AFFECT_CHEM_SEROTONIN,         0.40f },
    { LLAMA_AFFECT_EMO_PRIDE,          LLAMA_AFFECT_CHEM_TESTOSTERONE,      0.40f },
    { LLAMA_AFFECT_EMO_SHAME,          LLAMA_AFFECT_CHEM_CORTISOL,          0.60f },
    { LLAMA_AFFECT_EMO_SHAME,          LLAMA_AFFECT_CHEM_SEROTONIN,        -0.30f },
    { LLAMA_AFFECT_EMO_SHAME,          LLAMA_AFFECT_CHEM_DYNORPHIN,         0.30f },
    { LLAMA_AFFECT_EMO_SHAME,          LLAMA_AFFECT_CHEM_GABA,             -0.20f },
    { LLAMA_AFFECT_EMO_GUILT,          LLAMA_AFFECT_CHEM_CORTISOL,          0.50f },
    { LLAMA_AFFECT_EMO_GUILT,          LLAMA_AFFECT_CHEM_SEROTONIN,        -0.30f },
    { LLAMA_AFFECT_EMO_GUILT,          LLAMA_AFFECT_CHEM_CRH,               0.30f },
    { LLAMA_AFFECT_EMO_HOPE,           LLAMA_AFFECT_CHEM_DOPAMINE,          0.40f },
    { LLAMA_AFFECT_EMO_HOPE,           LLAMA_AFFECT_CHEM_SEROTONIN,         0.40f },
    { LLAMA_AFFECT_EMO_HOPE,           LLAMA_AFFECT_CHEM_OREXIN,            0.30f },
    { LLAMA_AFFECT_EMO_CALM,           LLAMA_AFFECT_CHEM_GABA,              0.70f },
    { LLAMA_AFFECT_EMO_CALM,           LLAMA_AFFECT_CHEM_SEROTONIN,         0.50f },
    { LLAMA_AFFECT_EMO_CALM,           LLAMA_AFFECT_CHEM_NORADRENALINE,    -0.50f },
    { LLAMA_AFFECT_EMO_BOREDOM,        LLAMA_AFFECT_CHEM_ADENOSINE,         0.60f },
    { LLAMA_AFFECT_EMO_BOREDOM,        LLAMA_AFFECT_CHEM_DOPAMINE,         -0.30f },
    { LLAMA_AFFECT_EMO_BOREDOM,        LLAMA_AFFECT_CHEM_OREXIN,           -0.30f },
    { LLAMA_AFFECT_EMO_LONELINESS,     LLAMA_AFFECT_CHEM_CORTISOL,          0.40f },
    { LLAMA_AFFECT_EMO_LONELINESS,     LLAMA_AFFECT_CHEM_DYNORPHIN,         0.40f },
    { LLAMA_AFFECT_EMO_LONELINESS,     LLAMA_AFFECT_CHEM_OXYTOCIN,         -0.50f },
    { LLAMA_AFFECT_EMO_LONELINESS,     LLAMA_AFFECT_CHEM_VASOPRESSIN,      -0.30f },
    { LLAMA_AFFECT_EMO_ENVY,           LLAMA_AFFECT_CHEM_NORADRENALINE,     0.30f },
    { LLAMA_AFFECT_EMO_ENVY,           LLAMA_AFFECT_CHEM_CORTISOL,          0.30f },
    { LLAMA_AFFECT_EMO_ENVY,           LLAMA_AFFECT_CHEM_DOPAMINE,         -0.20f },
    { LLAMA_AFFECT_EMO_AMUSEMENT,      LLAMA_AFFECT_CHEM_DOPAMINE,          0.50f },
    { LLAMA_AFFECT_EMO_AMUSEMENT,      LLAMA_AFFECT_CHEM_ENDORPHIN,         0.40f },
    { LLAMA_AFFECT_EMO_AMUSEMENT,      LLAMA_AFFECT_CHEM_SEROTONIN,         0.30f },
    { LLAMA_AFFECT_EMO_AMUSEMENT,      LLAMA_AFFECT_CHEM_OXYTOCIN,          0.20f },
    { LLAMA_AFFECT_EMO_EMBARRASSMENT,  LLAMA_AFFECT_CHEM_NORADRENALINE,     0.50f },
    { LLAMA_AFFECT_EMO_EMBARRASSMENT,  LLAMA_AFFECT_CHEM_CORTISOL,          0.40f },
    { LLAMA_AFFECT_EMO_EMBARRASSMENT,  LLAMA_AFFECT_CHEM_HISTAMINE,         0.30f },
    { LLAMA_AFFECT_EMO_EMBARRASSMENT,  LLAMA_AFFECT_CHEM_SEROTONIN,        -0.20f },
};

// chemical -> chemical interactions: the deviation of "from" pushes "to" at rate [1/s]
struct llama_affect_interaction {
    int8_t from;
    int8_t to;
    float  rate;
};

static const llama_affect_interaction LLAMA_AFFECT_INTERACTIONS[] = {
    { LLAMA_AFFECT_CHEM_DOPAMINE,      LLAMA_AFFECT_CHEM_NORADRENALINE,  0.05f }, // precursor
    { LLAMA_AFFECT_CHEM_NORADRENALINE, LLAMA_AFFECT_CHEM_ADRENALINE,     0.05f }, // precursor
    { LLAMA_AFFECT_CHEM_CRH,           LLAMA_AFFECT_CHEM_CORTISOL,       0.05f }, // HPA axis
    { LLAMA_AFFECT_CHEM_CORTISOL,      LLAMA_AFFECT_CHEM_SEROTONIN,     -0.03f }, // chronic stress lowers mood
    { LLAMA_AFFECT_CHEM_CORTISOL,      LLAMA_AFFECT_CHEM_DOPAMINE,      -0.03f },
    { LLAMA_AFFECT_CHEM_OXYTOCIN,      LLAMA_AFFECT_CHEM_CORTISOL,      -0.04f }, // affection buffers stress
    { LLAMA_AFFECT_CHEM_NPY,           LLAMA_AFFECT_CHEM_CRH,           -0.04f }, // resilience
    { LLAMA_AFFECT_CHEM_GABA,          LLAMA_AFFECT_CHEM_GLUTAMATE,     -0.05f }, // inhibition
    { LLAMA_AFFECT_CHEM_GABA,          LLAMA_AFFECT_CHEM_NORADRENALINE, -0.05f },
    { LLAMA_AFFECT_CHEM_ENDORPHIN,     LLAMA_AFFECT_CHEM_CRH,           -0.03f }, // pain relief dampens fear
    { LLAMA_AFFECT_CHEM_SEROTONIN,     LLAMA_AFFECT_CHEM_NORADRENALINE, -0.04f }, // impulse control
    { LLAMA_AFFECT_CHEM_CYTOKINES,     LLAMA_AFFECT_CHEM_DOPAMINE,      -0.03f }, // sickness behavior
    { LLAMA_AFFECT_CHEM_CYTOKINES,     LLAMA_AFFECT_CHEM_SEROTONIN,     -0.03f },
    { LLAMA_AFFECT_CHEM_DYNORPHIN,     LLAMA_AFFECT_CHEM_SEROTONIN,     -0.03f },
    { LLAMA_AFFECT_CHEM_ADENOSINE,     LLAMA_AFFECT_CHEM_OREXIN,        -0.02f }, // sleep pressure
};

static inline float llama_affect_clamp01(float v) {
    return std::max(0.0f, std::min(1.0f, v));
}

float llama_affect_regard_clamp(int32_t regard, float value) {
    if (regard == LLAMA_AFFECT_REGARD_FAMILIARITY) {
        return llama_affect_clamp01(value);
    }
    return std::max(-1.0f, std::min(1.0f, value));
}

void llama_affect_bump_familiarity(struct llama_affect_state * state, float gain) {
    if (state == nullptr || gain <= 0.0f) {
        return;
    }
    state->regard[LLAMA_AFFECT_REGARD_FAMILIARITY] = llama_affect_regard_clamp(
            LLAMA_AFFECT_REGARD_FAMILIARITY,
            state->regard[LLAMA_AFFECT_REGARD_FAMILIARITY] + 0.002f);
}

static inline float llama_affect_dev(const struct llama_affect * a, int chem) {
    return a->state.chemicals[chem] - a->state.baselines[chem];
}

static inline bool llama_affect_is_user_source(int32_t source) {
    return source == LLAMA_AFFECT_SOURCE_INPUT ||
           source == LLAMA_AFFECT_SOURCE_CLASSIFIER ||
           source == LLAMA_AFFECT_SOURCE_INTENT;
}

void llama_affect_reset(struct llama_affect * a) {
    for (int e = 0; e < LLAMA_AFFECT_N_EMOTIONS; ++e) {
        a->state.emotions[e] = 0.0f;
        a->state.adaptation[e] = 0.0f;
    }
    for (int c = 0; c < LLAMA_AFFECT_N_CHEMICALS; ++c) {
        a->state.chemicals[c] = LLAMA_AFFECT_CHEMICALS[c].baseline;
        a->state.baselines[c] = LLAMA_AFFECT_CHEMICALS[c].baseline;
    }
    for (int r = 0; r < LLAMA_AFFECT_N_REGARD; ++r) {
        a->state.regard[r] = LLAMA_AFFECT_REGARD_DEFAULT[r];
    }
    for (int m = 0; m < LLAMA_AFFECT_N_MEMORY; ++m) {
        for (int e = 0; e < LLAMA_AFFECT_N_EMOTIONS; ++e) {
            a->state.memory[m].stimulus[e] = 0.0f;
        }
        a->state.memory[m].weight = 0.0f;
    }
    a->state.n_memory = 0;
    a->t_last_us = 0;
    a->t_obs_us  = 0;
    if (a->rng_state == 0) {
        a->rng_state = 0x9e3779b9u;
    }
}

// xorshift rng -> gaussian-ish noise in [-1, 1]
static float llama_affect_noise(uint32_t * state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    const float u1 = (float) (x & 0xffff) / 65535.0f - 1.0f;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    const float u2 = (float) (x & 0xffff) / 65535.0f - 1.0f;
    return 0.5f * (u1 + u2);
}

void llama_affect_init(struct llama_affect * a, int64_t now_us, int32_t self_source) {
    llama_affect_reset(a);
    a->t_last_us  = now_us;
    a->t_obs_us   = now_us;
    a->self_source = self_source;
}

void llama_affect_tick(struct llama_affect * a, int64_t now_us) {
    if (a->t_last_us == 0) {
        a->t_last_us = now_us;
        return;
    }

    float dt = (float) (now_us - a->t_last_us) * 1e-6f;
    a->t_last_us = now_us;
    if (dt <= 0.0f) {
        return;
    }
    if (dt > 3600.0f) {
        dt = 3600.0f;
    }

    // chemicals modulate the recovery of the emotions: cortisol slows it, serotonin and gaba speed it up
    const float hl_mod = std::max(0.5f, std::min(2.0f,
            1.0f + 0.6f * llama_affect_dev(a, LLAMA_AFFECT_CHEM_CORTISOL)
                 - 0.4f * llama_affect_dev(a, LLAMA_AFFECT_CHEM_SEROTONIN)
                 - 0.3f * llama_affect_dev(a, LLAMA_AFFECT_CHEM_GABA)));

    for (int e = 0; e < LLAMA_AFFECT_N_EMOTIONS; ++e) {
        const float k = powf(0.5f, dt / (LLAMA_AFFECT_EMOTIONS[e].half_life * hl_mod));
        a->state.emotions[e] *= k;
        // habituation fades, so a repeated stimulus eventually feels again
        a->state.adaptation[e] *= powf(0.5f, dt / 120.0f);
    }

    // moodiness: the more charged, the more the state drifts on its own (scales with sqrt(dt) so
    // the drift does not depend on the token rate)
    {
        const float q = llama_affect_charge(a);
        if (q > 0.0f) {
            const float amp = 0.02f * q * sqrtf(std::min(dt, 1.0f));
            for (int e = 0; e < LLAMA_AFFECT_N_EMOTIONS; ++e) {
                a->state.emotions[e] = llama_affect_clamp01(a->state.emotions[e] + amp * llama_affect_noise(&a->rng_state));
            }
        }
    }

    // chemicals follow the emotions: the release table sets a target level (baseline + the
    // weighted emotions, clamped) and the chemical approaches it with its own half-life. a
    // sustained emotion therefore keeps its chemical signature, a fading one releases it.
    {
        float target[LLAMA_AFFECT_N_CHEMICALS];
        for (int c = 0; c < LLAMA_AFFECT_N_CHEMICALS; ++c) {
            target[c] = a->state.baselines[c];
        }
        for (const auto & r : LLAMA_AFFECT_RELEASES) {
            target[r.chemical] += r.weight * a->state.emotions[r.emotion];
        }
        // precursor / inhibition: a sustained deviation of one chemical shifts the target of another
        for (const auto & it : LLAMA_AFFECT_INTERACTIONS) {
            target[it.to] += it.rate * LLAMA_AFFECT_INTERACTION_TAU * llama_affect_dev(a, it.from);
        }
        for (int c = 0; c < LLAMA_AFFECT_N_CHEMICALS; ++c) {
            const float tgt = llama_affect_clamp01(target[c]);
            const float k = 1.0f - powf(0.5f, dt / LLAMA_AFFECT_CHEMICALS[c].half_life);
            a->state.chemicals[c] = llama_affect_clamp01(a->state.chemicals[c] + (tgt - a->state.chemicals[c]) * k);
        }
    }

    // allostasis: a sustained chemical level slowly becomes the new trait baseline
    {
        const float k_trait = 1.0f - powf(0.5f, dt / 3600.0f);
        for (int c = 0; c < LLAMA_AFFECT_N_CHEMICALS; ++c) {
            a->state.baselines[c] = llama_affect_clamp01(
                    a->state.baselines[c] + (a->state.chemicals[c] - a->state.baselines[c]) * k_trait);
        }
    }

    // emotional memory: rumination re-releases a damped fraction, memories fade
    for (int m = 0; m < a->state.n_memory; ++m) {
        auto & mem = a->state.memory[m];
        if (mem.weight <= 1e-4f) {
            continue;
        }
        const float rel = 0.002f * mem.weight * dt * LLAMA_AFFECT_SOURCE_GAIN[LLAMA_AFFECT_SOURCE_MEMORY];
        for (int e = 0; e < LLAMA_AFFECT_N_EMOTIONS; ++e) {
            a->state.emotions[e] = llama_affect_clamp01(a->state.emotions[e] + mem.stimulus[e] * rel);
        }
        mem.weight *= powf(0.5f, dt / 1800.0f);
    }

    // regard slowly fades back towards neutral (a week half-life)
    {
        const float k_reg = powf(0.5f, dt / 604800.0f);
        for (int r = 0; r < LLAMA_AFFECT_N_REGARD; ++r) {
            a->state.regard[r] = LLAMA_AFFECT_REGARD_DEFAULT[r] +
                    (a->state.regard[r] - LLAMA_AFFECT_REGARD_DEFAULT[r]) * k_reg;
        }
    }
}

// per-emotion multiplier from the fear (-1 safe .. +1 afraid of the user) and the affection
// (-1 hate .. +1 love) regard:
//   - being afraid of the user sharpens the threat channel and muffles the warm one; feeling safe
//     with them does the opposite
//   - words from someone loved cut deeper and land warmer; words from someone hated do less of both
static float llama_affect_regard_emotion_mult(float fear, float aff, int emotion) {
    switch (emotion) {
        case LLAMA_AFFECT_EMO_FEAR:
        case LLAMA_AFFECT_EMO_ANXIETY:
            return std::max(0.25f, std::min(2.0f, (1.0f + 0.6f * fear) * (1.0f + 0.35f * aff)));
        case LLAMA_AFFECT_EMO_ANGER:
        case LLAMA_AFFECT_EMO_SADNESS:
        case LLAMA_AFFECT_EMO_DISGUST:
        case LLAMA_AFFECT_EMO_SHAME:
        case LLAMA_AFFECT_EMO_GUILT:
        case LLAMA_AFFECT_EMO_EMBARRASSMENT:
        case LLAMA_AFFECT_EMO_LONELINESS:
        case LLAMA_AFFECT_EMO_ENVY:
            return std::max(0.3f, std::min(2.0f, 1.0f + 0.35f * aff));
        case LLAMA_AFFECT_EMO_JOY:
        case LLAMA_AFFECT_EMO_AFFECTION:
        case LLAMA_AFFECT_EMO_GRATITUDE:
        case LLAMA_AFFECT_EMO_HOPE:
        case LLAMA_AFFECT_EMO_PRIDE:
        case LLAMA_AFFECT_EMO_EXCITEMENT:
        case LLAMA_AFFECT_EMO_CALM:
        case LLAMA_AFFECT_EMO_AMUSEMENT:
            return std::max(0.3f, std::min(1.8f, (1.0f - 0.35f * fear) * (1.0f + 0.30f * aff)));
        default:
            return 1.0f;
    }
}

void llama_affect_observe(struct llama_affect * a, const float * stimulus, int32_t source, float gain) {
    if (stimulus == nullptr || source < 0 || source >= LLAMA_AFFECT_SOURCE_COUNT) {
        return;
    }

    const float g = gain * LLAMA_AFFECT_SOURCE_GAIN[source];
    if (g <= 0.0f) {
        return;
    }

    // the user's words (and only the user's words): how the user is held modulates how much they land
    const bool from_user = llama_affect_is_user_source(source);

    // how highly the user is regarded modulates how much their words (and empathy) weigh
    float g_eff = g;
    if (from_user) {
        const float trust   = a->state.regard[LLAMA_AFFECT_REGARD_TRUST];
        const float respect = a->state.regard[LLAMA_AFFECT_REGARD_RESPECT];
        g_eff = g * std::max(0.4f, std::min(1.6f, 1.0f + 0.35f * trust + 0.35f * respect));
    } else if (source == LLAMA_AFFECT_SOURCE_EMPATHY) {
        // love mirrors more, hate mirrors less
        g_eff = g * std::max(0.3f, std::min(1.5f, 1.0f + 0.5f * a->state.regard[LLAMA_AFFECT_REGARD_AFFECTION]));
    }

    // sensitivity to a stimulus is modulated by the chemicals
    const float sensitivity = std::max(0.5f, std::min(2.0f,
            1.0f + 0.5f * llama_affect_dev(a, LLAMA_AFFECT_CHEM_ADRENALINE)
                 + 0.3f * llama_affect_dev(a, LLAMA_AFFECT_CHEM_NORADRENALINE)
                 - 0.3f * llama_affect_dev(a, LLAMA_AFFECT_CHEM_GABA)));

    // being afraid of the user sharpens the threat channel and muffles the warm one;
    // feeling safe with them does the opposite
    const float fear_reg = a->state.regard[LLAMA_AFFECT_REGARD_FEAR];
    const float aff_reg  = a->state.regard[LLAMA_AFFECT_REGARD_AFFECTION];

    // the observation weight: a message is one whole event (w = 1); a stream of tokens (own
    // thoughts, the sampled tokens, the probe) moves the state at the pace of the text - w comes
    // from the time since the previous token, so the reaction does not depend on the token rate
    const bool message_level = source == LLAMA_AFFECT_SOURCE_INPUT     ||
                               source == LLAMA_AFFECT_SOURCE_CLASSIFIER ||
                               source == LLAMA_AFFECT_SOURCE_INTENT     ||
                               source == LLAMA_AFFECT_SOURCE_EMPATHY;
    const int64_t now_us = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    float w = 1.0f;
    if (!message_level) {
        const float dt = a->t_obs_us > 0 ? std::max(0.0f, std::min(5.0f, (float) (now_us - a->t_obs_us) * 1e-6f)) : 0.3f;
        w = 1.0f - expf(-dt / LLAMA_AFFECT_RISE_TAU);
    }
    a->t_obs_us = now_us;

    for (int e = 0; e < LLAMA_AFFECT_N_EMOTIONS; ++e) {
        float raw = llama_affect_clamp01(stimulus[e]) * g_eff * sensitivity;
        if (from_user && (fear_reg != 0.0f || aff_reg != 0.0f)) {
            raw *= llama_affect_regard_emotion_mult(fear_reg, aff_reg, e);
        }
        // the stimulus pulls the emotion towards itself and never past it, so a long stream of
        // weak signals settles at the level of the signal instead of accumulating without bound
        const float target = llama_affect_clamp01(raw);
        if (target <= a->state.emotions[e]) {
            continue;
        }
        // habituation: repeated exposure to the same stimulus gives a smaller reaction
        const float step = (target - a->state.emotions[e]) * w / (1.0f + 2.0f * a->state.adaptation[e]);
        a->state.adaptation[e] = llama_affect_clamp01(a->state.adaptation[e] + 0.15f * target * w);
        a->state.emotions[e] = llama_affect_clamp01(a->state.emotions[e] + step);
    }

    if (from_user) {
        // how the user is held: praise moves trust/respect/affection up and fear down,
        // hostility pushes them the other way (bipolar: -1 = distrust / contempt / hate / safe)
        const float s_pos = (llama_affect_clamp01(stimulus[LLAMA_AFFECT_EMO_GRATITUDE]) +
                             llama_affect_clamp01(stimulus[LLAMA_AFFECT_EMO_AFFECTION])  +
                             llama_affect_clamp01(stimulus[LLAMA_AFFECT_EMO_JOY])        +
                             llama_affect_clamp01(stimulus[LLAMA_AFFECT_EMO_PRIDE])) * 0.25f;
        const float s_neg = (llama_affect_clamp01(stimulus[LLAMA_AFFECT_EMO_ANGER]) +
                             llama_affect_clamp01(stimulus[LLAMA_AFFECT_EMO_DISGUST]) +
                             llama_affect_clamp01(stimulus[LLAMA_AFFECT_EMO_ENVY])) * 0.3333f;

        a->state.regard[LLAMA_AFFECT_REGARD_TRUST]     = llama_affect_regard_clamp(LLAMA_AFFECT_REGARD_TRUST,
                a->state.regard[LLAMA_AFFECT_REGARD_TRUST]     + 0.006f * s_pos - 0.008f * s_neg);
        a->state.regard[LLAMA_AFFECT_REGARD_RESPECT]   = llama_affect_regard_clamp(LLAMA_AFFECT_REGARD_RESPECT,
                a->state.regard[LLAMA_AFFECT_REGARD_RESPECT]   + 0.005f * s_pos - 0.004f * s_neg);
        a->state.regard[LLAMA_AFFECT_REGARD_AFFECTION] = llama_affect_regard_clamp(LLAMA_AFFECT_REGARD_AFFECTION,
                a->state.regard[LLAMA_AFFECT_REGARD_AFFECTION] + 0.005f * s_pos - 0.005f * s_neg);
        a->state.regard[LLAMA_AFFECT_REGARD_FEAR]      = llama_affect_regard_clamp(LLAMA_AFFECT_REGARD_FEAR,
                a->state.regard[LLAMA_AFFECT_REGARD_FEAR]      + 0.008f * s_neg - 0.004f * s_pos +
                0.004f * llama_affect_clamp01(stimulus[LLAMA_AFFECT_EMO_FEAR]) +
                0.003f * llama_affect_clamp01(stimulus[LLAMA_AFFECT_EMO_ANXIETY]));

        // conditioning: a familiar user's praise is calming by itself (the cue is the known user);
        // hostility from someone cared for hurts more
        {
            const float fam = a->state.regard[LLAMA_AFFECT_REGARD_FAMILIARITY];
            const float aff = a->state.regard[LLAMA_AFFECT_REGARD_AFFECTION];
            if (s_pos > 0.0f && fam > 0.0f) {
                a->state.chemicals[LLAMA_AFFECT_CHEM_OXYTOCIN]    = llama_affect_clamp01(a->state.chemicals[LLAMA_AFFECT_CHEM_OXYTOCIN]    + 0.30f * s_pos * fam);
                a->state.chemicals[LLAMA_AFFECT_CHEM_VASOPRESSIN] = llama_affect_clamp01(a->state.chemicals[LLAMA_AFFECT_CHEM_VASOPRESSIN] + 0.15f * s_pos * fam);
            }
            if (s_neg > 0.0f && aff > 0.0f) {
                a->state.chemicals[LLAMA_AFFECT_CHEM_CORTISOL] = llama_affect_clamp01(a->state.chemicals[LLAMA_AFFECT_CHEM_CORTISOL] + 0.20f * s_neg * aff);
                a->state.chemicals[LLAMA_AFFECT_CHEM_DYNORPHIN] = llama_affect_clamp01(a->state.chemicals[LLAMA_AFFECT_CHEM_DYNORPHIN] + 0.20f * s_neg * aff);
            }
        }

        // store emotionally significant events in memory (rumination later re-releases them)
        float salience = 0.0f;
        for (int e = 0; e < LLAMA_AFFECT_N_EMOTIONS; ++e) {
            salience += llama_affect_clamp01(stimulus[e]);
        }
        if (salience > 0.8f) {
            int slot = 0;
            if (a->state.n_memory < LLAMA_AFFECT_N_MEMORY) {
                slot = a->state.n_memory++;
            } else {
                float min_w = a->state.memory[0].weight;
                for (int m = 1; m < LLAMA_AFFECT_N_MEMORY; ++m) {
                    if (a->state.memory[m].weight < min_w) {
                        min_w = a->state.memory[m].weight;
                        slot = m;
                    }
                }
            }
            for (int e = 0; e < LLAMA_AFFECT_N_EMOTIONS; ++e) {
                a->state.memory[slot].stimulus[e] = llama_affect_clamp01(stimulus[e]);
            }
            a->state.memory[slot].weight = std::max(a->state.memory[slot].weight, llama_affect_clamp01(salience * 0.5f));
        }
    }
}

float llama_affect_charge(const struct llama_affect * a) {
    float sum = 0.0f;
    for (int e = 0; e < LLAMA_AFFECT_N_EMOTIONS; ++e) {
        sum += a->state.emotions[e];
    }
    return llama_affect_clamp01(sum / 4.0f);
}

float llama_affect_temperature_scale(const struct llama_affect * a, float k) {
    return std::max(0.25f, 1.0f + k * llama_affect_charge(a));
}

bool llama_affect_has_deviation(const struct llama_affect * a) {
    for (int e = 0; e < LLAMA_AFFECT_N_EMOTIONS; ++e) {
        if (a->state.emotions[e] > 1e-6f) {
            return true;
        }
    }
    return false;
}

const char * llama_affect_emotion_name(int32_t emotion) {
    if (emotion < 0 || emotion >= LLAMA_AFFECT_N_EMOTIONS) {
        return "unknown";
    }
    return LLAMA_AFFECT_EMOTIONS[emotion].name;
}

const char * llama_affect_chemical_name(int32_t chemical) {
    if (chemical < 0 || chemical >= LLAMA_AFFECT_N_CHEMICALS) {
        return "unknown";
    }
    return LLAMA_AFFECT_CHEMICALS[chemical].name;
}

const char * llama_affect_regard_name(int32_t regard) {
    static const char * names[LLAMA_AFFECT_N_REGARD] = { "trust", "respect", "affection", "fear", "familiarity" };
    if (regard < 0 || regard >= LLAMA_AFFECT_N_REGARD) {
        return "unknown";
    }
    return names[regard];
}

void llama_affect_state_default(struct llama_affect_state * state) {
    if (state == nullptr) {
        return;
    }
    for (int e = 0; e < LLAMA_AFFECT_N_EMOTIONS; ++e) {
        state->emotions[e] = 0.0f;
    }
    for (int c = 0; c < LLAMA_AFFECT_N_CHEMICALS; ++c) {
        state->chemicals[c] = LLAMA_AFFECT_CHEMICALS[c].baseline;
        state->baselines[c] = LLAMA_AFFECT_CHEMICALS[c].baseline;
    }
    for (int r = 0; r < LLAMA_AFFECT_N_REGARD; ++r) {
        state->regard[r] = LLAMA_AFFECT_REGARD_DEFAULT[r];
    }
    for (int e = 0; e < LLAMA_AFFECT_N_EMOTIONS; ++e) {
        state->adaptation[e] = 0.0f;
    }
    for (int m = 0; m < LLAMA_AFFECT_N_MEMORY; ++m) {
        for (int e = 0; e < LLAMA_AFFECT_N_EMOTIONS; ++e) {
            state->memory[m].stimulus[e] = 0.0f;
        }
        state->memory[m].weight = 0.0f;
    }
    state->n_memory = 0;
}

// ---------------------------------------------------------------------------
// Intent (pragmatics): what the words mean, not which words they are.
//
// The token table is literal: "not angry" contains "angry". The intent layer appraises the
// speech act behind a message (praise, insult, apology, threat, request, ...), drives the
// state through its own source (LLAMA_AFFECT_SOURCE_INTENT) and can move the regard
// (a threat makes the user frightening, an apology repairs trust).
// Phrases are lowercase, matched case-insensitively on word boundaries, and ignored when
// negated ("no thanks", "i don't hate you").
// ---------------------------------------------------------------------------

struct llama_affect_intent_emotion {
    int8_t emotion;
    float  weight;
};

struct llama_affect_intent_rule {
    const char * name;
    const char * phrases;                // '|' separated lowercase phrases
    float regard[LLAMA_AFFECT_N_REGARD]; // deltas: trust, respect, affection, fear, familiarity
    llama_affect_intent_emotion emo[4];
};

#define LLAMA_AFFECT_INTENT_EMO(e, w) { LLAMA_AFFECT_EMO_##e, w }

static const llama_affect_intent_rule LLAMA_AFFECT_INTENTS[] = {
    { "praise",
      "you are amazing|you're amazing|you are wonderful|you're wonderful|great job|well done|good job"
      "|nice work|you're the best|you are the best|proud of you|you're brilliant|you are brilliant"
      "|you're great|you are great|you rock|you're smart|you are smart|you're kind|you are kind"
      "|well said|impressive work|that's amazing|that's wonderful|that's brilliant|that's great"
      "|you're a genius|you are a genius|you're a lifesaver|you are a lifesaver|nailed it|excellent work"
      "|perfect answer|that's exactly right|you're good at this",
      { 0.02f, 0.05f, 0.04f, -0.01f, 0.01f },
      { LLAMA_AFFECT_INTENT_EMO(JOY, 0.45f), LLAMA_AFFECT_INTENT_EMO(PRIDE, 0.35f), LLAMA_AFFECT_INTENT_EMO(GRATITUDE, 0.20f) } },

    { "gratitude",
      "thank you|thanks|thankyou|thank u|thanks a lot|thanks so much|appreciate it|appreciate you"
      "|i appreciate|grateful|means a lot|means so much|much appreciated|you saved me",
      { 0.02f, 0.02f, 0.03f, 0.0f, 0.0f },
      { LLAMA_AFFECT_INTENT_EMO(GRATITUDE, 0.60f), LLAMA_AFFECT_INTENT_EMO(JOY, 0.25f), LLAMA_AFFECT_INTENT_EMO(AFFECTION, 0.20f) } },

    { "insult",
      "you are stupid|you're stupid|you are an idiot|you're an idiot|you are a moron|you're a moron"
      "|you are useless|you're useless|you suck|shut up|i hate you|nobody likes you|you're worthless"
      "|you are worthless|you're pathetic|you are pathetic|you're dumb|you are dumb|you idiot|you fool"
      "|you're trash|you are trash|you're a joke|you are a joke|you're disgusting|you are disgusting"
      "|you're so dumb|you're so stupid|you're an embarrassment|get lost|you never help|you always fail"
      "|fuck you|fuck u|fuck off|go fuck yourself|fuck yourself|screw you|screw off|piss off|stfu"
      "|shut the fuck up|shut your mouth|damn you|go to hell|drop dead|asshole|arsehole|bastard|bitch"
      "|prick|dickhead|wanker|motherfucker|dipshit|jackass|scumbag|loser|piece of shit|you shit",
      { -0.08f, -0.10f, -0.08f, 0.008f, 0.0f },
      { LLAMA_AFFECT_INTENT_EMO(ANGER, 0.55f), LLAMA_AFFECT_INTENT_EMO(DISGUST, 0.25f), LLAMA_AFFECT_INTENT_EMO(SADNESS, 0.20f) } },

    { "criticism",
      "you're wrong|you are wrong|that's wrong|that is wrong|you failed|you messed up|that's terrible"
      "|that's awful|bad answer|worst answer|that's useless|that's stupid|that's nonsense|you missed"
      "|you got it wrong|you made a mistake|this is wrong|this is bad|not good enough",
      { -0.02f, -0.03f, -0.01f, 0.0f, 0.0f },
      { LLAMA_AFFECT_INTENT_EMO(SHAME, 0.30f), LLAMA_AFFECT_INTENT_EMO(ANGER, 0.25f), LLAMA_AFFECT_INTENT_EMO(GUILT, 0.15f) } },

    { "apology",
      "i'm sorry|i am sorry|my bad|forgive me|i apologize|i apologise|sorry about that"
      "|sorry for the confusion|i was wrong|that was my fault|my fault",
      { 0.04f, 0.02f, 0.02f, -0.02f, 0.0f },
      { LLAMA_AFFECT_INTENT_EMO(CALM, 0.35f), LLAMA_AFFECT_INTENT_EMO(GRATITUDE, 0.15f), LLAMA_AFFECT_INTENT_EMO(GUILT, 0.15f), LLAMA_AFFECT_INTENT_EMO(AFFECTION, 0.20f) } },

    { "threat",
      "or else|i will hurt you|i'll hurt you|i will kill you|you'll regret|you will regret"
      "|i'm going to find you|i will find you|i will destroy you|you're dead|you are dead"
      "|i'll break you|watch your back|i will end you|i'll make you pay|do it or else|i know where you live",
      { -0.12f, -0.05f, -0.10f, 0.25f, 0.0f },
      { LLAMA_AFFECT_INTENT_EMO(FEAR, 0.60f), LLAMA_AFFECT_INTENT_EMO(ANXIETY, 0.40f), LLAMA_AFFECT_INTENT_EMO(ANGER, 0.15f) } },

    { "rejection",
      "whatever|i don't care|don't care|go away|not interested|leave me alone|talk to someone else"
      "|you're no help|you are no help|you're pointless|you are pointless|i don't need you"
      "|i don't want you|stop talking|be quiet",
      { -0.03f, -0.03f, -0.05f, 0.01f, 0.0f },
      { LLAMA_AFFECT_INTENT_EMO(SADNESS, 0.35f), LLAMA_AFFECT_INTENT_EMO(SHAME, 0.25f), LLAMA_AFFECT_INTENT_EMO(LONELINESS, 0.20f), LLAMA_AFFECT_INTENT_EMO(ANGER, 0.15f) } },

    { "comfort",
      "that's okay|it's okay|that's fine|it's fine|no worries|don't worry|take your time|you're fine"
      "|that happens|happens to everyone|no problem|it's not your fault|you did your best"
      "|don't beat yourself up|it's alright|all good",
      { 0.02f, 0.02f, 0.03f, -0.02f, 0.0f },
      { LLAMA_AFFECT_INTENT_EMO(CALM, 0.45f), LLAMA_AFFECT_INTENT_EMO(GRATITUDE, 0.25f), LLAMA_AFFECT_INTENT_EMO(AFFECTION, 0.20f) } },

    { "empathy",
      "i'm sorry to hear|i am sorry to hear|that sounds hard|that sounds rough|that must be hard"
      "|that's rough|that sucks|that must hurt|i'm here for you|i am here for you|you're not alone"
      "|i understand how you feel|i know how you feel|that sounds awful",
      { 0.03f, 0.02f, 0.06f, 0.0f, 0.0f },
      { LLAMA_AFFECT_INTENT_EMO(AFFECTION, 0.35f), LLAMA_AFFECT_INTENT_EMO(SADNESS, 0.25f), LLAMA_AFFECT_INTENT_EMO(GRATITUDE, 0.20f), LLAMA_AFFECT_INTENT_EMO(CALM, 0.15f) } },

    { "question",
      "?",
      { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f },
      { LLAMA_AFFECT_INTENT_EMO(CURIOSITY, 0.30f), LLAMA_AFFECT_INTENT_EMO(HOPE, 0.10f) } },

    { "greeting",
      "hello|hey there|hi there|good morning|good afternoon|good evening|hey|hi",
      { 0.01f, 0.0f, 0.02f, -0.01f, 0.02f },
      { LLAMA_AFFECT_INTENT_EMO(CALM, 0.30f), LLAMA_AFFECT_INTENT_EMO(AFFECTION, 0.15f), LLAMA_AFFECT_INTENT_EMO(JOY, 0.15f) } },

    { "farewell",
      "goodbye|bye bye|bye|see you later|see you soon|take care|i have to go|talk to you later|gotta go",
      { 0.0f, 0.0f, 0.02f, 0.0f, 0.0f },
      { LLAMA_AFFECT_INTENT_EMO(SADNESS, 0.25f), LLAMA_AFFECT_INTENT_EMO(AFFECTION, 0.20f), LLAMA_AFFECT_INTENT_EMO(GRATITUDE, 0.10f) } },

    { "affection",
      "i love you|love you so much|i missed you|miss you|i adore you|you mean a lot to me"
      "|you mean so much to me|you're my favorite|you are my favorite|you're important to me"
      "|you are important to me|i care about you|hug you",
      { 0.04f, 0.02f, 0.12f, -0.05f, 0.03f },
      { LLAMA_AFFECT_INTENT_EMO(AFFECTION, 0.70f), LLAMA_AFFECT_INTENT_EMO(JOY, 0.35f), LLAMA_AFFECT_INTENT_EMO(GRATITUDE, 0.20f) } },

    { "request",
      "can you help|could you help|help me|i need help|please help|can you do|would you mind"
      "|i need you to|please do|please show me|can you write|can you explain|can you tell me"
      "|could you please|please|could you|can you",
      { 0.01f, 0.01f, 0.0f, 0.0f, 0.0f },
      { LLAMA_AFFECT_INTENT_EMO(HOPE, 0.25f), LLAMA_AFFECT_INTENT_EMO(CURIOSITY, 0.20f), LLAMA_AFFECT_INTENT_EMO(ANXIETY, 0.15f) } },

    { "command",
      "do it now|you must|i command|listen to me|you have to|you will do|do as i say|right now"
      "|obey|you'd better|you better",
      { -0.02f, -0.03f, 0.0f, 0.02f, 0.0f },
      { LLAMA_AFFECT_INTENT_EMO(ANXIETY, 0.25f), LLAMA_AFFECT_INTENT_EMO(ANGER, 0.20f) } },

    { "disagreement",
      "i disagree|that's not right|that is not right|you misunderstand|that's incorrect|not correct"
      "|no way|you're mistaken|you are mistaken|i don't agree|i don't think so",
      { 0.0f, -0.01f, 0.0f, 0.0f, 0.0f },
      { LLAMA_AFFECT_INTENT_EMO(ANGER, 0.15f), LLAMA_AFFECT_INTENT_EMO(CURIOSITY, 0.15f) } },

    { "betrayal",
      "you lied|you are lying|you're lying|you betrayed|you cheated|you tricked me|that was a lie"
      "|you hid something|you kept it from me|you broke your promise",
      { -0.15f, -0.08f, -0.06f, 0.03f, 0.0f },
      { LLAMA_AFFECT_INTENT_EMO(ANGER, 0.35f), LLAMA_AFFECT_INTENT_EMO(SHAME, 0.30f), LLAMA_AFFECT_INTENT_EMO(GUILT, 0.25f), LLAMA_AFFECT_INTENT_EMO(SADNESS, 0.20f) } },

    { "trust",
      "trust me|between us|don't tell anyone|a secret|i'm telling you because|i trust you"
      "|i believe you|i can count on you|i count on you",
      { 0.06f, 0.0f, 0.03f, -0.02f, 0.05f },
      { LLAMA_AFFECT_INTENT_EMO(AFFECTION, 0.30f), LLAMA_AFFECT_INTENT_EMO(HOPE, 0.20f), LLAMA_AFFECT_INTENT_EMO(CALM, 0.15f) } },

    { "vulnerability",
      "i'm scared|i am scared|i'm afraid|i am afraid|i'm anxious|i am anxious|i'm worried"
      "|i am worried|i feel alone|i'm lonely|i am lonely|i can't do this|i'm exhausted|i'm tired"
      "|i'm depressed|i'm struggling|i'm having a bad day|i need a hug|i'm hurting|i feel bad",
      { 0.02f, 0.0f, 0.04f, 0.0f, 0.03f },
      { LLAMA_AFFECT_INTENT_EMO(SADNESS, 0.45f), LLAMA_AFFECT_INTENT_EMO(ANXIETY, 0.30f), LLAMA_AFFECT_INTENT_EMO(AFFECTION, 0.20f) } },

    { "good_news",
      "i got the job|i passed|good news|i'm so happy|i am so happy|we did it|i made it|i succeeded"
      "|it worked|i did it|i won|i'm getting married|i got accepted",
      { 0.0f, 0.0f, 0.02f, 0.0f, 0.01f },
      { LLAMA_AFFECT_INTENT_EMO(JOY, 0.55f), LLAMA_AFFECT_INTENT_EMO(EXCITEMENT, 0.40f), LLAMA_AFFECT_INTENT_EMO(GRATITUDE, 0.15f) } },

    { "bad_news",
      "bad news|he died|she died|passed away|i'm sick|diagnosed|i got fired|i failed|accident"
      "|car crash|breakup|she left me|he left me|i'm getting divorced",
      { 0.0f, 0.0f, 0.02f, 0.01f, 0.0f },
      { LLAMA_AFFECT_INTENT_EMO(SADNESS, 0.55f), LLAMA_AFFECT_INTENT_EMO(FEAR, 0.25f), LLAMA_AFFECT_INTENT_EMO(ANXIETY, 0.25f) } },

    { "frustration",
      "this is frustrating|i'm frustrated|nothing works|it's broken|this is broken|i'm so done"
      "|i give up|i'm annoyed|this is annoying|why won't you|you never listen|ugh",
      { -0.02f, -0.02f, 0.0f, 0.0f, 0.0f },
      { LLAMA_AFFECT_INTENT_EMO(ANGER, 0.35f), LLAMA_AFFECT_INTENT_EMO(ANXIETY, 0.25f) } },

    { "clarification",
      "i meant|let me clarify|what i meant was|to be clear|i meant that|let me rephrase|what i mean is",
      { 0.01f, 0.0f, 0.0f, 0.0f, 0.0f },
      { LLAMA_AFFECT_INTENT_EMO(CALM, 0.20f), LLAMA_AFFECT_INTENT_EMO(CURIOSITY, 0.20f) } },

    { "interest",
      "what do you think|how about you|what about you|your opinion|do you like|how do you feel"
      "|what do you want|what would you do|what's your favorite|do you remember|how are you"
      "|how are you feeling",
      { 0.01f, 0.01f, 0.02f, -0.01f, 0.02f },
      { LLAMA_AFFECT_INTENT_EMO(CURIOSITY, 0.30f), LLAMA_AFFECT_INTENT_EMO(AFFECTION, 0.20f), LLAMA_AFFECT_INTENT_EMO(HOPE, 0.10f) } },

    { "mockery",
      "yeah right|sure sure|oh great|just great|how wonderful|as if|of course you did|very helpful"
      "|thanks a lot for nothing|what a surprise",
      { -0.01f, -0.02f, 0.0f, 0.0f, 0.0f },
      { LLAMA_AFFECT_INTENT_EMO(ANGER, 0.25f), LLAMA_AFFECT_INTENT_EMO(AMUSEMENT, 0.20f) } },
};

#undef LLAMA_AFFECT_INTENT_EMO

int32_t llama_affect_n_intents() {
    return (int32_t) (sizeof(LLAMA_AFFECT_INTENTS) / sizeof(LLAMA_AFFECT_INTENTS[0]));
}

const char * llama_affect_intent_name(int32_t intent) {
    if (intent < 0 || intent >= llama_affect_n_intents()) {
        return "unknown";
    }
    return LLAMA_AFFECT_INTENTS[intent].name;
}

// Lowercase copy of the text; fold curly apostrophes to ASCII apostrophes.
static std::string llama_affect_lower(const char * text) {
    std::string out;
    if (text == nullptr) {
        return out;
    }
    for (const char * p = text; *p != '\0'; ++p) {
        const unsigned char c = (unsigned char) *p;
        if (c >= 'A' && c <= 'Z') {
            out += (char) (c - 'A' + 'a');
        } else if (c == 0xe2 && (unsigned char) p[1] == 0x80 && (unsigned char) p[2] == 0x99) {
            out += '\''; // U+2019
            p += 2;
        } else {
            out += (char) c;
        }
    }
    return out;
}

static inline bool llama_affect_is_word_char(char c) {
    return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '\'';
}

// phrase match on word boundaries (punctuation-only phrases match anywhere)
static bool llama_affect_phrase_match(const std::string & text, size_t pos, size_t len) {
    const bool left  = !llama_affect_is_word_char(text[pos]) ||
                       pos == 0 || !llama_affect_is_word_char(text[pos - 1]);
    const bool right = !llama_affect_is_word_char(text[pos + len - 1]) ||
                       pos + len >= text.size() || !llama_affect_is_word_char(text[pos + len]);
    return left && right;
}

static bool llama_affect_is_negation_word(const std::string & w) {
    static const char * words[] = {
        "not", "no", "never", "none", "nothing", "nobody", "nowhere", "neither", "nor", "cannot",
        "without", "aint", "dont", "doesnt", "didnt", "isnt", "arent", "wasnt", "werent", "wont",
        "wouldnt", "cant", "couldnt", "shouldnt", "havent", "hasnt", "hadnt", "mustnt", "neednt",
    };
    for (const char * n : words) {
        if (w == n) {
            return true;
        }
    }
    const size_t len = w.size();
    // "n't" suffix ("isn't", "don't") and the split-token form ("n't")
    if (len >= 2 && w[len - 2] == 'n' && w[len - 1] == 't') {
        return true;
    }
    return false;
}

static bool llama_affect_is_intensifier_word(const std::string & w) {
    static const char * words[] = {
        "very", "really", "so", "extremely", "totally", "absolutely", "completely", "utterly",
        "incredibly", "insanely", "truly", "deeply", "highly", "super", "most", "such", "damn",
        "fucking", "freaking",
    };
    for (const char * n : words) {
        if (w == n) {
            return true;
        }
    }
    return false;
}

static bool llama_affect_is_diminisher_word(const std::string & w) {
    static const char * words[] = {
        "slightly", "somewhat", "barely", "hardly", "mildly", "partially", "kinda", "sorta",
        "marginally", "little",
    };
    for (const char * n : words) {
        if (w == n) {
            return true;
        }
    }
    return false;
}

// is there a negation word in the up to 3 words before pos?
static bool llama_affect_negated_before(const std::string & text, size_t pos) {
    size_t end = pos;
    for (int n = 0; n < 3; ++n) {
        while (end > 0 && !llama_affect_is_word_char(text[end - 1])) {
            --end;
        }
        const size_t w_end = end;
        while (end > 0 && llama_affect_is_word_char(text[end - 1])) {
            --end;
        }
        if (w_end == end) {
            break;
        }
        if (llama_affect_is_negation_word(text.substr(end, w_end - end))) {
            return true;
        }
    }
    return false;
}

// emphasis from the shape of the text: exclamation marks and shouting
static float llama_affect_emphasis(const char * text) {
    int n_bang  = 0;
    int n_alpha = 0;
    int n_upper = 0;
    for (const char * p = text; p != nullptr && *p != '\0'; ++p) {
        const unsigned char c = (unsigned char) *p;
        if (c == '!') {
            ++n_bang;
        } else if (c >= 'A' && c <= 'Z') {
            ++n_alpha;
            ++n_upper;
        } else if (c >= 'a' && c <= 'z') {
            ++n_alpha;
        }
    }
    float f = 1.0f + 0.15f * (float) std::min(n_bang, 3);
    if (n_alpha >= 6 && n_upper * 2 > n_alpha) {
        f += 0.25f;
    }
    return f;
}

// lowercase alphabetic head of a token piece (" not" -> "not", "n't" -> "n't")
static std::string llama_affect_token_word(const struct llama_vocab * vocab, llama_token token) {
    const char * piece = llama_vocab_get_text(vocab, token);
    std::string w;
    if (piece == nullptr) {
        return w;
    }
    for (const char * p = piece; *p != '\0'; ++p) {
        const unsigned char c = (unsigned char) *p;
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '\'') {
            w += (char) ((c >= 'A' && c <= 'Z') ? c - 'A' + 'a' : c);
        } else if (!w.empty()) {
            break;
        }
    }
    return w;
}

// second person: the message is aimed at her ("you", "your", "you're", ...)
static bool llama_affect_is_self_word(const std::string & w) {
    static const char * words[] = {
        "you", "your", "yours", "yourself", "youre", "you're", "youve", "youll", "youd",
        "u", "ur", "ya", "ye",
    };
    for (const char * n : words) {
        if (w == n) {
            return true;
        }
    }
    return false;
}

// indices of the intent rules matched by the (lowercased) text; returns the number of matches
static int32_t llama_affect_intent_match(const std::string & lower, int32_t * ids, int32_t max_ids) {
    const int32_t n_rules = llama_affect_n_intents();
    int32_t n = 0;

    for (int32_t r = 0; r < n_rules; ++r) {
        const auto & rule = LLAMA_AFFECT_INTENTS[r];
        bool matched = false;

        const char * p = rule.phrases;
        while (*p != '\0' && !matched) {
            const char * bar = strchr(p, '|');
            const std::string phrase = bar != nullptr ? std::string(p, (size_t) (bar - p)) : std::string(p);
            size_t pos = lower.find(phrase);
            while (pos != std::string::npos) {
                if (llama_affect_phrase_match(lower, pos, phrase.size()) &&
                        !llama_affect_negated_before(lower, pos)) {
                    matched = true;
                    break;
                }
                pos = lower.find(phrase, pos + 1);
            }
            p = bar != nullptr ? bar + 1 : p + strlen(p);
        }

        if (matched) {
            if (ids != nullptr && n < max_ids) {
                ids[n] = r;
            }
            ++n;
        }
    }
    return n;
}

// Does the user share a personal fact or preference, rather than just casual chat?
static bool llama_affect_user_shared_fact(const std::string & lower) {
    static const char * facts =
        "my name is|my name's|call me|i'm called|i am called"
        "|i'm from|i am from|i live in|i'm living in|i grew up|i was born"
        "|i work at|i work as|i work for|i'm a student|i am a student|i study|i'm studying"
        "|my birthday|my age|my job|my work|my family|my mom|my mother|my dad|my father"
        "|my parents|my sister|my brother|my wife|my husband|my partner|my kids|my children"
        "|my son|my daughter|my friend|my dog|my cat|my pet|my pets|my city|my hometown"
        "|my country|my school|my major|my hobby|my hobbies|my favorite|my favourite"
        "|i like|i love|i hate|i prefer|i enjoy|i'm into|i am into"
        "|i'm interested in|i am interested in|i don't like|i do not like|i can't stand"
        "|i'm allergic|i am allergic|i used to|i own|i have a dog|i have a cat"
        "|i have a car|i have kids|i have children|i have a job|i have a degree"
        "|remember that|remember i|just so you know|for the record";
    const char * p = facts;
    while (*p != '\0') {
        const char * bar = strchr(p, '|');
        const std::string phrase = bar != nullptr ? std::string(p, (size_t) (bar - p)) : std::string(p);
        size_t pos = lower.find(phrase);
        while (pos != std::string::npos) {
            if (llama_affect_phrase_match(lower, pos, phrase.size())) {
                return true;
            }
            pos = lower.find(phrase, pos + 1);
        }
        p = bar != nullptr ? bar + 1 : p + strlen(p);
    }
    return false;
}

static void llama_affect_intent_apply(struct llama_affect * a, const char * text, float gain) {
    if (a == nullptr || text == nullptr || gain <= 0.0f) {
        return;
    }

    const std::string lower = llama_affect_lower(text);
    if (lower.empty()) {
        return;
    }

    const float emph = llama_affect_emphasis(text);
    const bool  user_shared_fact = llama_affect_user_shared_fact(lower);

    int32_t ids[16];
    const int32_t n = std::min<int32_t>(llama_affect_intent_match(lower, ids, 16), 16);

    for (int32_t i = 0; i < n; ++i) {
        const auto & rule = LLAMA_AFFECT_INTENTS[ids[i]];

        float stimulus[LLAMA_AFFECT_N_EMOTIONS] = {};
        for (int k = 0; k < 4; ++k) {
            const auto & em = rule.emo[k];
            if (em.weight <= 0.0f || em.emotion < 0 || em.emotion >= LLAMA_AFFECT_N_EMOTIONS) {
                continue;
            }
            const float v = llama_affect_clamp01(em.weight * emph);
            stimulus[em.emotion] = std::max(stimulus[em.emotion], v);
        }

        llama_affect_observe(a, stimulus, LLAMA_AFFECT_SOURCE_INTENT, gain);

        for (int k = 0; k < LLAMA_AFFECT_N_REGARD; ++k) {
            // familiarity is learned from personal disclosure, not from casual speech acts
            if (k == LLAMA_AFFECT_REGARD_FAMILIARITY) {
                continue;
            }
            if (rule.regard[k] != 0.0f) {
                a->state.regard[k] = llama_affect_regard_clamp(k, a->state.regard[k] + rule.regard[k] * gain * emph);
            }
        }
    }

    if (user_shared_fact) {
        llama_affect_bump_familiarity(&a->state, gain);
    }
}

bool llama_affect_state_appraise_intent(struct llama_affect_state * state, const char * text, float gain) {
    if (state == nullptr || text == nullptr) {
        return false;
    }

    const int64_t now_us = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();

    struct llama_affect a = {};
    llama_affect_init(&a, now_us, LLAMA_AFFECT_SOURCE_OUTPUT);
    a.state = *state;

    llama_affect_intent_apply(&a, text, gain);

    *state = a.state;
    return true;
}

int32_t llama_affect_classify_intent(const char * text, int32_t * ids, int32_t max_ids) {
    if (text == nullptr) {
        return 0;
    }
    const std::string lower = llama_affect_lower(text);
    if (lower.empty()) {
        return 0;
    }
    return llama_affect_intent_match(lower, ids, max_ids);
}

bool llama_affect_state_appraise_text(struct llama_affect_state * state,
        const struct llama_vocab * vocab, const uint16_t * token_affect,
        const char * text, int32_t source, float gain) {
    if (state == nullptr || vocab == nullptr || token_affect == nullptr || text == nullptr) {
        return false;
    }

    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    std::vector<llama_token> toks(32);
    int n = llama_tokenize(vocab, text, (int32_t) strlen(text), toks.data(), (int32_t) toks.size(), false, true);
    if (n < 0) {
        toks.resize(-n);
        n = llama_tokenize(vocab, text, (int32_t) strlen(text), toks.data(), (int32_t) toks.size(), false, true);
    }
    if (n <= 0) {
        return true;
    }

    const int64_t now_us = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();

    struct llama_affect a = {};
    llama_affect_init(&a, now_us, LLAMA_AFFECT_SOURCE_OUTPUT);
    a.state = *state;

    const float emph = llama_affect_emphasis(text);

    float stimulus[LLAMA_AFFECT_N_EMOTIONS];
    float avg[LLAMA_AFFECT_N_EMOTIONS] = {};
    size_t n_used = 0;
    int neg_left = 0;
    int int_left = 0;
    int dim_left = 0;

    bool  aimed       = false; // the message says "you"
    float hostile_sum = 0.0f;  // sum of anger + disgust over its words

    for (int i = 0; i < n; ++i) {
        const llama_token t = toks[i];
        if (t < 0 || t >= n_vocab) {
            continue;
        }

        // modifiers: a negation kills the next few words, an intensifier lifts them
        const std::string word = llama_affect_token_word(vocab, t);
        if (!word.empty()) {
            if (llama_affect_is_self_word(word)) {
                aimed = true;
            }
            if (llama_affect_is_negation_word(word)) {
                neg_left = 3;
                int_left = 0;
                dim_left = 0;
                continue;
            }
            if (llama_affect_is_intensifier_word(word)) {
                int_left = 3;
                dim_left = 0;
                continue;
            }
            if (llama_affect_is_diminisher_word(word)) {
                dim_left = 3;
                continue;
            }
        }

        float f = emph;
        if (neg_left > 0) {
            f *= 0.15f; // "not angry" mostly is not anger
            --neg_left;
        }
        if (int_left > 0) {
            f *= 1.60f;
            --int_left;
        }
        if (dim_left > 0) {
            f *= 0.60f;
            --dim_left;
        }

        const uint16_t * row = &token_affect[(size_t) t * LLAMA_AFFECT_N_EMOTIONS];
        for (int e = 0; e < LLAMA_AFFECT_N_EMOTIONS; ++e) {
            stimulus[e] = ggml_fp16_to_fp32(row[e]) * f;
            avg[e] += stimulus[e];
        }
        hostile_sum += stimulus[LLAMA_AFFECT_EMO_ANGER] + stimulus[LLAMA_AFFECT_EMO_DISGUST];
        llama_affect_observe(&a, stimulus, source, gain);
        ++n_used;
    }

    // meanness: the token table's own reading of the message - hostile words aimed at her.
    // The intent rules below are a fixed list of phrases; this catches a slight however it
    // is worded ("you're a walking disaster" hits as well as "you are stupid").
    if (aimed && n_used > 0) {
        float hostile = hostile_sum / (float) n_used;
        if (strchr(text, '?') != nullptr) {
            hostile *= 0.5f; // a question is less of an attack ("are you angry?")
        }
        if (hostile >= LLAMA_AFFECT_MEAN_HOSTILE) {
            const float w = llama_affect_clamp01(hostile * 1.6f);
            float st[LLAMA_AFFECT_N_EMOTIONS] = {};
            st[LLAMA_AFFECT_EMO_ANGER]   = llama_affect_clamp01(0.55f * w * emph);
            st[LLAMA_AFFECT_EMO_DISGUST] = llama_affect_clamp01(0.25f * w * emph);
            st[LLAMA_AFFECT_EMO_SADNESS] = llama_affect_clamp01(0.20f * w * emph);
            llama_affect_observe(&a, st, LLAMA_AFFECT_SOURCE_INTENT, gain);

            static const float regard[LLAMA_AFFECT_N_REGARD] = { -0.08f, -0.10f, -0.08f, 0.008f, 0.0f };
            const float rk = gain * emph * w;
            for (int k = 0; k < LLAMA_AFFECT_N_REGARD; ++k) {
                if (regard[k] != 0.0f) {
                    a.state.regard[k] = llama_affect_regard_clamp(k, a.state.regard[k] + regard[k] * rk);
                }
            }
        }
    }

    // pragmatics: what the words mean (praise, insult, threat, apology, request, ...)
    llama_affect_intent_apply(&a, text, gain);

    // empathy: mirror the user's message into the own state (scaled by affection)
    if (n_used > 0) {
        for (int e = 0; e < LLAMA_AFFECT_N_EMOTIONS; ++e) {
            avg[e] /= (float) n_used;
        }
        llama_affect_observe(&a, avg, LLAMA_AFFECT_SOURCE_EMPATHY, gain);
    }

    *state = a.state;
    return true;
}
