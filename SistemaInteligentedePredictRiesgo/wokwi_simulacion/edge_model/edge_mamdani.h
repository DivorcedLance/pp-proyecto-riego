// edge_mamdani.h
// Motor de inferencia Mamdani portado de expert_system.py.
// 22 reglas, 4 universos de entrada (MOI, Temp, Hum, ETc) y 5 de salida
// (no_regar, riego_minimo, regar, riego_intenso, riego_urgente).
// Defuzzificacion por centroide.
#ifndef EDGE_MAMDANI_H
#define EDGE_MAMDANI_H

#include <Arduino.h>

struct MamdaniResult {
    float score;          // 0-100
    const char* label;    // texto (no_regar, regar, etc.)
    int   n_rules_active; // cuantas reglas se activaron
};

// Entrada: moi [0..100], temp [0..50], humidity [0..100], etc [0..2]
MamdaniResult mamdani_eval(float moi, float temp, float humidity, float etc);

#endif
