#pragma once

#include "llama.h"

#include <cstdint>

//
// Engine-level affect ("feelings") state machine.
//
// Hybrid model (all values in [0, 1]):
//   - emotions[21] are the primary state: updated by stimuli (lexicon tokens, classifier
//     events, own thoughts), each decays towards 0 with its own half-life
//   - emotions release chemicals[24] (emotion -> chemical signature), chemicals interact
//     (precursor / inhibition / buffering terms) and decay on their own half-lives
//   - chemicals modulate back: recovery half-life of the emotions and stimulus sensitivity
//   - charge = normalized emotional excess; drives the temperature modulation
//
// No prompt tokens are involved: the state lives in the affect sampler (src/llama-sampler.cpp).
//

enum llama_affect_emotion_id {
    LLAMA_AFFECT_EMO_JOY = 0,
    LLAMA_AFFECT_EMO_SADNESS,
    LLAMA_AFFECT_EMO_ANGER,
    LLAMA_AFFECT_EMO_FEAR,
    LLAMA_AFFECT_EMO_ANXIETY,
    LLAMA_AFFECT_EMO_DISGUST,
    LLAMA_AFFECT_EMO_SURPRISE,
    LLAMA_AFFECT_EMO_CURIOSITY,
    LLAMA_AFFECT_EMO_EXCITEMENT,
    LLAMA_AFFECT_EMO_AFFECTION,
    LLAMA_AFFECT_EMO_GRATITUDE,
    LLAMA_AFFECT_EMO_PRIDE,
    LLAMA_AFFECT_EMO_SHAME,
    LLAMA_AFFECT_EMO_GUILT,
    LLAMA_AFFECT_EMO_HOPE,
    LLAMA_AFFECT_EMO_CALM,
    LLAMA_AFFECT_EMO_BOREDOM,
    LLAMA_AFFECT_EMO_LONELINESS,
    LLAMA_AFFECT_EMO_ENVY,
    LLAMA_AFFECT_EMO_AMUSEMENT,
    LLAMA_AFFECT_EMO_EMBARRASSMENT,
};

enum llama_affect_chemical_id {
    LLAMA_AFFECT_CHEM_DOPAMINE = 0,
    LLAMA_AFFECT_CHEM_SEROTONIN,
    LLAMA_AFFECT_CHEM_NORADRENALINE,
    LLAMA_AFFECT_CHEM_ADRENALINE,
    LLAMA_AFFECT_CHEM_CORTISOL,
    LLAMA_AFFECT_CHEM_OXYTOCIN,
    LLAMA_AFFECT_CHEM_ENDORPHIN,
    LLAMA_AFFECT_CHEM_GABA,
    LLAMA_AFFECT_CHEM_GLUTAMATE,
    LLAMA_AFFECT_CHEM_ACETYLCHOLINE,
    LLAMA_AFFECT_CHEM_TESTOSTERONE,
    LLAMA_AFFECT_CHEM_MELATONIN,
    LLAMA_AFFECT_CHEM_VASOPRESSIN,
    LLAMA_AFFECT_CHEM_ENDOCANNABINOID,
    LLAMA_AFFECT_CHEM_DYNORPHIN,
    LLAMA_AFFECT_CHEM_NPY,
    LLAMA_AFFECT_CHEM_CRH,
    LLAMA_AFFECT_CHEM_ADENOSINE,
    LLAMA_AFFECT_CHEM_OREXIN,
    LLAMA_AFFECT_CHEM_GLUCOSE,
    LLAMA_AFFECT_CHEM_CYTOKINES,
    LLAMA_AFFECT_CHEM_BDNF,
    LLAMA_AFFECT_CHEM_HISTAMINE,
    LLAMA_AFFECT_CHEM_PROLACTIN,
};

#define LLAMA_AFFECT_SOURCE_COUNT 8

struct llama_affect_emotion_info {
    const char * name;
    float half_life; // seconds, decay towards 0
};

struct llama_affect_chemical_info {
    const char * name;
    float half_life; // seconds, decay towards baseline
    float baseline;  // [0, 1]
};

extern const llama_affect_emotion_info  LLAMA_AFFECT_EMOTIONS  [LLAMA_AFFECT_N_EMOTIONS];
extern const llama_affect_chemical_info LLAMA_AFFECT_CHEMICALS [LLAMA_AFFECT_N_CHEMICALS];

// stimulus gain per source (see enum llama_affect_source)
extern const float LLAMA_AFFECT_SOURCE_GAIN[LLAMA_AFFECT_SOURCE_COUNT];

// default regard (see enum llama_affect_regard_id)
extern const float LLAMA_AFFECT_REGARD_DEFAULT[LLAMA_AFFECT_N_REGARD];

// clamp a regard value into its valid range (bipolar -1..1, familiarity 0..1)
float llama_affect_regard_clamp(int32_t regard, float value);

// number of intent rules (see llama_affect_classify_intent)
int32_t llama_affect_n_intents();

// affect context attached to the sampler
struct llama_affect {
    struct llama_affect_state state; // everything persistent (emotions, chemicals, baselines, regard, adaptation, memory)
    int64_t  t_last_us;
    int64_t  t_obs_us;      // time of the last observation (the stimulus dynamics are time based)
    int32_t  self_source; // source used for accepted tokens (THOUGHT / OUTPUT)
    uint32_t rng_state; // moodiness noise
};

void llama_affect_init(struct llama_affect * a, int64_t now_us, int32_t self_source);
void llama_affect_reset(struct llama_affect * a);

// decay of the emotions and the chemicals + chemical interactions
void llama_affect_tick(struct llama_affect * a, int64_t now_us);

// apply a stimulus vector (LLAMA_AFFECT_N_EMOTIONS floats, 0..1) to the state
void llama_affect_observe(struct llama_affect * a, const float * stimulus, int32_t source, float gain);

// advance familiarity once for a user interaction (not once per token or intent)
void llama_affect_bump_familiarity(struct llama_affect_state * state, float gain);

// total emotional charge in [0, 1]
float llama_affect_charge(const struct llama_affect * a);

// temperature multiplier: 1 + k * charge
float llama_affect_temperature_scale(const struct llama_affect * a, float k);

bool llama_affect_has_deviation(const struct llama_affect * a);
