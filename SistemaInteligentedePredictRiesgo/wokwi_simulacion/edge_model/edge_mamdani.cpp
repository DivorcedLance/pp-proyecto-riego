// edge_mamdani.cpp
// Puerto directo de expert_system.py: misma fuzzificacion, mismas 22
// reglas, misma defuzzificacion por centroide. Las funciones de
// pertenencia se calculan on-the-fly; el universo de salida es un
// array de 201 puntos (0..100 paso 0.5) para mantener el centroide
// exacto sin necesidad de numpy.
#include "edge_mamdani.h"
#include <math.h>
#include <stddef.h>

// --- Funciones de pertenencia (mismas formulas que expert_system.py) ---
static inline float trap(float x, float a, float b, float c, float d) {
    if (x <= a || x >= d) return 0.0f;
    if (x >= b && x <= c) return 1.0f;
    if (x >  a && x <  b) return (x - a) / (b - a);
    /* c < x < d */
    return (d - x) / (d - c);
}
static inline float tri(float x, float a, float b, float c) {
    return trap(x, a, b, b, c);
}

// --- Universos (steps de 0.5) ---
#define UNIV_STEPS 201
static float UNIVERSE[UNIV_STEPS];
static bool universe_init = false;
static void init_universe() {
    if (universe_init) return;
    for (int i = 0; i < UNIV_STEPS; i++) UNIVERSE[i] = i * 0.5f;
    universe_init = true;
}

// --- Fuzzificacion entradas (idéntica a expert_system.py) ---
static void moi_sets(float moi, float out[5]) {
    out[0] = trap(moi,  0,  0, 15, 30);  // muy_seco
    out[1] = tri (moi, 20, 37, 52);     // seco
    out[2] = trap(moi, 52, 60, 78, 86);  // optimo
    out[3] = tri (moi, 78, 88, 96);     // humedo
    out[4] = trap(moi, 90, 96,100,100);  // saturado
}
static void temp_sets(float t, float out[5]) {
    out[0] = trap(t,  0,  0, 12, 18);   // fria
    out[1] = tri (t, 14, 20, 26);       // fresca
    out[2] = trap(t, 18, 20, 24, 28);   // optima
    out[3] = tri (t, 25, 32, 40);       // calida
    out[4] = trap(t, 36, 42, 50, 50);   // extrema
}
static void hum_sets(float h, float out[5]) {
    out[0] = trap(h,  0,  0, 20, 35);   // muy_seca
    out[1] = tri (h, 25, 40, 55);       // seca
    out[2] = tri (h, 45, 60, 75);       // moderada
    out[3] = tri (h, 65, 78, 90);       // alta
    out[4] = trap(h, 85, 92,100,100);  // muy_alta
}
static void etc_sets(float e, float out[4]) {
    out[0] = trap(e, 0.0f, 0.0f, 0.20f, 0.50f);  // baja
    out[1] = tri (e, 0.30f, 0.65f, 1.00f);       // media
    out[2] = tri (e, 0.80f, 1.15f, 1.50f);       // alta
    out[3] = trap(e, 1.30f, 1.60f, 2.00f, 2.00f);// extrema
}

// --- Conjuntos de salida ---
enum OutSet { OUT_NO_REGAR=0, OUT_MINIMO, OUT_REGAR, OUT_INTENSO, OUT_URGENTE, N_OUT };
static float out_set_membership(OutSet s, float x) {
    switch (s) {
        case OUT_NO_REGAR:  return trap(x,  0,  0, 10, 25);
        case OUT_MINIMO:    return tri (x, 15, 30, 45);
        case OUT_REGAR:     return tri (x, 40, 55, 70);
        case OUT_INTENSO:   return tri (x, 60, 75, 90);
        case OUT_URGENTE:   return trap(x, 80, 90,100,100);
        default: return 0.0f;
    }
}

// --- Reglas (22, identicas a expert_system.py:lines 156-210) ---
struct Rule { float strength; OutSet out; };
#define MIN2(a,b) ((a)<(b)?(a):(b))
#define MIN3(a,b,c) MIN2(MIN2(a,b),c)

static void build_rules(const float m[5], const float t[5], const float h[5],
                        const float e[4], Rule out_rules[24], int* n_out) {
    int n = 0;
    // EMERGENCIAS
    out_rules[n++] = { MIN2(m[0], t[4]),                OUT_URGENTE };
    out_rules[n++] = { MIN2(m[0], e[3]),                OUT_URGENTE };
    out_rules[n++] = { MIN3(m[0], h[0], t[3]),          OUT_URGENTE };
    // INTENSO
    out_rules[n++] = { m[0],                              OUT_INTENSO };
    out_rules[n++] = { MIN2(m[1], t[4]),                OUT_INTENSO };
    out_rules[n++] = { MIN3(m[1], h[0], e[2]),          OUT_INTENSO };
    out_rules[n++] = { MIN2(m[1], e[3]),                OUT_INTENSO };
    // REGAR
    out_rules[n++] = { MIN2(m[1], t[3]),                OUT_REGAR };
    out_rules[n++] = { MIN2(m[1], h[1]),                OUT_REGAR };
    out_rules[n++] = { MIN2(m[1], e[1]),                OUT_REGAR };
    out_rules[n++] = { MIN3(m[2], t[3], h[1]),          OUT_REGAR };
    out_rules[n++] = { MIN2(m[2], e[2]),                OUT_REGAR };
    out_rules[n++] = { MIN2(m[1], t[1]),                OUT_REGAR };
    // MINIMO
    out_rules[n++] = { MIN2(m[2], t[2]),                OUT_MINIMO };
    out_rules[n++] = { MIN2(m[2], h[2]),                OUT_MINIMO };
    out_rules[n++] = { MIN2(m[2], t[0]),                OUT_MINIMO };
    out_rules[n++] = { MIN3(m[1], t[0], h[3]),          OUT_MINIMO };
    // NO REGAR
    out_rules[n++] = { m[3],                              OUT_NO_REGAR };
    out_rules[n++] = { m[4],                              OUT_NO_REGAR };
    out_rules[n++] = { MIN3(m[2], h[4], t[0]),          OUT_NO_REGAR };
    out_rules[n++] = { MIN2(m[3], h[4]),                OUT_NO_REGAR };
    out_rules[n++] = { MIN3(e[0], m[2], h[3]),          OUT_NO_REGAR };
    *n_out = n;
}

// --- Defuzzificacion (centroide) ---
static float centroid(const float aggregated[UNIV_STEPS]) {
    float num = 0, den = 0;
    for (int i = 0; i < UNIV_STEPS; i++) {
        num += UNIVERSE[i] * aggregated[i];
        den += aggregated[i];
    }
    if (den < 1e-6f) return 0.0f;
    return num / den;
}

static const char* label_for_score(float s) {
    if (s < 22.5f) return "no_regar";
    if (s < 47.5f) return "riego_minimo";
    if (s < 65.0f) return "regar";
    if (s < 85.0f) return "riego_intenso";
    return "riego_urgente";
}

MamdaniResult mamdani_eval(float moi, float temp, float humidity, float etc) {
    init_universe();
    MamdaniResult res = {0.0f, "no_regar", 0};

    float m[5], t[5], h[5], e[4];
    moi_sets(moi, m);
    temp_sets(temp, t);
    hum_sets(humidity, h);
    etc_sets(etc, e);

    Rule rules[24]; int n_rules = 0;
    build_rules(m, t, h, e, rules, &n_rules);

    float aggregated[UNIV_STEPS] = {0};
    int n_active = 0;
    for (int r = 0; r < n_rules; r++) {
        if (rules[r].strength <= 0.0f) continue;
        n_active++;
        for (int i = 0; i < UNIV_STEPS; i++) {
            float mem = out_set_membership(rules[r].out, UNIVERSE[i]);
            float clipped = MIN2(mem, rules[r].strength);
            if (clipped > aggregated[i]) aggregated[i] = clipped;
        }
    }
    res.score = centroid(aggregated);
    res.label = label_for_score(res.score);
    res.n_rules_active = n_active;
    return res;
}
