// edge_ai.h -- API de inferencia on-device
#ifndef EDGE_AI_H
#define EDGE_AI_H

#include <Arduino.h>
#include "edge_features.h"
#include "edge_mamdani.h"

struct EdgeAIResult {
    int      ml_signal;            // 0/1: prediccion RF (voto mayoritario)
    float    ml_confidence;        // prob. RF [0..1]
    float    gb_logodds;           // log-odds acumulado del GB
    int      gb_signal;            // 0/1: prediccion GB (sigmoid > 0.5)
    float    gb_confidence;        // sigmoid -> [0..1]
    MamdaniResult mamdani;          // score Mamdani + label
    int      actuator_signal;      // decision final (0/1)
    float    actuator_confidence;  // [0..1]
    const char* prediction_text;   // "Requiere Riego" | "No Requiere Riego"
    int      n_models;             // cuantos modelos aportan al voto final
};

// Inferencia completa: features -> RF + GB + Mamdani -> voto final.
//   - La senal final es 1 si CUALQUIERA de los 3 (RF, GB, Mamdani>=50) dice "regar".
//   - Confidence = promedio de las confianzas de los modelos que aportan 1.
EdgeAIResult edge_ai_predict(int crop_enc, int soil_enc, int seedling_enc,
                              ArandanoStage stage,
                              float moi, float temp, float humidity);

#endif
