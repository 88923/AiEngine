#include "llama-affect.h"

#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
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
};

const float LLAMA_AFFECT_REGARD_DEFAULT[LLAMA_AFFECT_N_REGARD] = {
    /* TRUST       */ 0.50f,
    /* RESPECT     */ 0.50f,
    /* AFFECTION   */ 0.30f,
    /* FAMILIARITY */ 0.00f,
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

static inline float llama_affect_dev(const struct llama_affect * a, int chem) {
    return a->state.chemicals[chem] - a->state.baselines[chem];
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

    // moodiness: the more charged, the more the state drifts on its own
    {
        const float q = llama_affect_charge(a);
        if (q > 0.0f) {
            const float amp = 0.02f * q;
            for (int e = 0; e < LLAMA_AFFECT_N_EMOTIONS; ++e) {
                a->state.emotions[e] = llama_affect_clamp01(a->state.emotions[e] + amp * llama_affect_noise(&a->rng_state));
            }
        }
    }

    // chemicals decay towards their (drifting) baseline
    for (int c = 0; c < LLAMA_AFFECT_N_CHEMICALS; ++c) {
        const auto & info = LLAMA_AFFECT_CHEMICALS[c];
        const float k = powf(0.5f, dt / info.half_life);
        a->state.chemicals[c] = a->state.baselines[c] + (a->state.chemicals[c] - a->state.baselines[c]) * k;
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

    // regard slowly fades back towards the default (a week half-life)
    {
        const float k_reg = powf(0.5f, dt / 604800.0f);
        for (int r = 0; r < LLAMA_AFFECT_N_REGARD; ++r) {
            a->state.regard[r] = LLAMA_AFFECT_REGARD_DEFAULT[r] +
                    (a->state.regard[r] - LLAMA_AFFECT_REGARD_DEFAULT[r]) * k_reg;
        }
    }

    // chemical -> chemical interactions (explicit step on the deviations from baseline)
    const float dt_i = std::min(dt, 10.0f);
    float delta[LLAMA_AFFECT_N_CHEMICALS] = {};
    for (const auto & it : LLAMA_AFFECT_INTERACTIONS) {
        delta[it.to] += it.rate * llama_affect_dev(a, it.from) * dt_i;
    }
    for (int c = 0; c < LLAMA_AFFECT_N_CHEMICALS; ++c) {
        a->state.chemicals[c] = llama_affect_clamp01(a->state.chemicals[c] + delta[c]);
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

    // how highly the user is regarded modulates how much their words (and empathy) weigh
    float g_eff = g;
    if (source == LLAMA_AFFECT_SOURCE_INPUT || source == LLAMA_AFFECT_SOURCE_CLASSIFIER) {
        g_eff = g * std::max(0.5f, std::min(1.5f,
                0.5f + 0.5f * a->state.regard[LLAMA_AFFECT_REGARD_TRUST]
                     + 0.5f * a->state.regard[LLAMA_AFFECT_REGARD_RESPECT]));
    } else if (source == LLAMA_AFFECT_SOURCE_EMPATHY) {
        g_eff = g * std::max(0.5f, std::min(1.5f, 0.5f + a->state.regard[LLAMA_AFFECT_REGARD_AFFECTION]));
    }

    // sensitivity to a stimulus is modulated by the chemicals
    const float sensitivity = std::max(0.5f, std::min(2.0f,
            1.0f + 0.5f * llama_affect_dev(a, LLAMA_AFFECT_CHEM_ADRENALINE)
                 + 0.3f * llama_affect_dev(a, LLAMA_AFFECT_CHEM_NORADRENALINE)
                 - 0.3f * llama_affect_dev(a, LLAMA_AFFECT_CHEM_GABA)));

    float delta[LLAMA_AFFECT_N_EMOTIONS];
    for (int e = 0; e < LLAMA_AFFECT_N_EMOTIONS; ++e) {
        const float raw = llama_affect_clamp01(stimulus[e]) * g_eff * sensitivity;
        // habituation: repeated exposure to the same stimulus gives a smaller reaction
        delta[e] = raw / (1.0f + 2.0f * a->state.adaptation[e]);
        a->state.adaptation[e] = llama_affect_clamp01(a->state.adaptation[e] + 0.15f * raw);
        a->state.emotions[e] = llama_affect_clamp01(a->state.emotions[e] + delta[e]);
    }

    for (const auto & r : LLAMA_AFFECT_RELEASES) {
        a->state.chemicals[r.chemical] = llama_affect_clamp01(
                a->state.chemicals[r.chemical] + delta[r.emotion] * r.weight);
    }

    if (source == LLAMA_AFFECT_SOURCE_INPUT || source == LLAMA_AFFECT_SOURCE_CLASSIFIER) {
        // how highly the user is regarded: praise lifts trust/respect/affection,
        // hostility erodes trust (more) and the other dims (less)
        const float s_pos = (llama_affect_clamp01(stimulus[LLAMA_AFFECT_EMO_GRATITUDE]) +
                             llama_affect_clamp01(stimulus[LLAMA_AFFECT_EMO_AFFECTION])  +
                             llama_affect_clamp01(stimulus[LLAMA_AFFECT_EMO_JOY])        +
                             llama_affect_clamp01(stimulus[LLAMA_AFFECT_EMO_PRIDE])) * 0.25f;
        const float s_neg = (llama_affect_clamp01(stimulus[LLAMA_AFFECT_EMO_ANGER]) +
                             llama_affect_clamp01(stimulus[LLAMA_AFFECT_EMO_DISGUST]) +
                             llama_affect_clamp01(stimulus[LLAMA_AFFECT_EMO_ENVY])) * 0.3333f;

        a->state.regard[LLAMA_AFFECT_REGARD_TRUST]       = llama_affect_clamp01(a->state.regard[LLAMA_AFFECT_REGARD_TRUST]       + 0.004f * s_pos - 0.006f * s_neg);
        a->state.regard[LLAMA_AFFECT_REGARD_RESPECT]     = llama_affect_clamp01(a->state.regard[LLAMA_AFFECT_REGARD_RESPECT]     + 0.003f * s_pos - 0.002f * s_neg);
        a->state.regard[LLAMA_AFFECT_REGARD_AFFECTION]   = llama_affect_clamp01(a->state.regard[LLAMA_AFFECT_REGARD_AFFECTION]   + 0.003f * s_pos - 0.002f * s_neg);
        a->state.regard[LLAMA_AFFECT_REGARD_FAMILIARITY] = llama_affect_clamp01(a->state.regard[LLAMA_AFFECT_REGARD_FAMILIARITY] + 0.002f);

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
    static const char * names[LLAMA_AFFECT_N_REGARD] = { "trust", "respect", "affection", "familiarity" };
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

    float stimulus[LLAMA_AFFECT_N_EMOTIONS];
    float avg[LLAMA_AFFECT_N_EMOTIONS] = {};
    size_t n_used = 0;
    for (int i = 0; i < n; ++i) {
        const llama_token t = toks[i];
        if (t < 0 || t >= n_vocab) {
            continue;
        }
        const uint16_t * row = &token_affect[(size_t) t * LLAMA_AFFECT_N_EMOTIONS];
        for (int e = 0; e < LLAMA_AFFECT_N_EMOTIONS; ++e) {
            stimulus[e] = ggml_fp16_to_fp32(row[e]);
            avg[e] += stimulus[e];
        }
        llama_affect_observe(&a, stimulus, source, gain);
        ++n_used;
    }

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
