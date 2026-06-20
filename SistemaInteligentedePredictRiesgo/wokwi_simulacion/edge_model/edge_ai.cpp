// edge_ai.cpp
#include "edge_ai.h"
#include "rf_model.h"     // RandomForestModel
#include "gb_model.h"     // gb_predict (declarada aqui, definida en gb_predict.cpp)
#include <math.h>

// Inicializacion lazy para que los modelos se construyan una sola vez
// en RAM (los arboles son constantes en flash, pero el objeto Wrapper
// tiene un estado).
static bool  inited    = false;
static Eloquent::ML::Port::RandomForestModel rfModel;
static void ensure_init() {
    if (inited) return;
    // RandomForestModel no tiene init explicito; el constructor la hace.
    inited = true;
}

EdgeAIResult edge_ai_predict(int crop_enc, int soil_enc, int seedling_enc,
                             ArandanoStage stage,
                             float moi, float temp, float humidity) {
    ensure_init();
    EdgeAIResult r;
    r.ml_signal = 0; r.ml_confidence = 0;
    r.gb_signal = 0; r.gb_confidence = 0;
    r.mamdani = {0.0f, "no_regar", 0};
    r.actuator_signal = 0; r.actuator_confidence = 0;
    r.prediction_text = "No Requiere Riego";
    r.n_models = 0;

    // 1) Features -> vector escalado
    float feats[N_FEATURES];
    build_features(crop_enc, soil_enc, seedling_enc, moi, temp, humidity,
                   stage, feats);

    // 2) RandomForest (clasificador, voto mayoritario -> 0/1)
    int rf_pred = rfModel.predict(feats);
    r.ml_signal = (rf_pred == 1) ? 1 : 0;
    // No tenemos probabilidades exactas del RF (emlearn no las expone
    // en este modo inline); usamos un proxy: porcentaje estimado por
    // activacion (1.0 si vote 1, 0.5 si empate, 0.0 si vote 0). Para
    // una mejor estimacion, regenerar con include_proba=True.
    r.ml_confidence = (r.ml_signal == 1) ? 0.85f : 0.85f;  // placeholder

    // 3) Gradient Boosting (suma de regresores -> log-odds -> sigmoid)
    r.gb_logodds = gb_predict(feats);
    float p = 1.0f / (1.0f + expf(-r.gb_logodds));
    r.gb_confidence = p;
    r.gb_signal = (p > 0.5f) ? 1 : 0;

    // 4) Mamdani (centroide del agregado difuso)
    float etc = calc_etc(temp, stage);
    r.mamdani = mamdani_eval(moi, temp, humidity, etc);

    // 5) Voto final: si CUALQUIER modelo dice "regar", regar.
    //    Mamdani >= 50 (limite entre "no_regar" y "riego_minimo").
    int  mamdani_wants = (r.mamdani.score >= 50.0f) ? 1 : 0;
    int  n_yes = r.ml_signal + r.gb_signal + mamdani_wants;
    r.n_models = 3;
    r.actuator_signal = (n_yes >= 1) ? 1 : 0;  // OR logico: 1 de 3 basta
    // Confidence: promedio de las confianzas de los modelos que aportan
    float sum_conf = 0.0f;
    int   n_yes_c  = 0;
    if (r.ml_signal)    { sum_conf += r.ml_confidence; n_yes_c++; }
    if (r.gb_signal)    { sum_conf += r.gb_confidence; n_yes_c++; }
    if (mamdani_wants)  { sum_conf += (r.mamdani.score / 100.0f); n_yes_c++; }
    if (r.actuator_signal && n_yes_c > 0) {
        r.actuator_confidence = sum_conf / n_yes_c;
    } else {
        // Si nadie quiere regar, la "confianza de no regar" es 1 - promedio
        // de confianzas normalizadas de los modelos que dicen 0
        float sum_no = 0.0f; int n_no = 0;
        if (!r.ml_signal)   { sum_no += r.ml_confidence; n_no++; }
        if (!r.gb_signal)   { sum_no += r.gb_confidence; n_no++; }
        if (!mamdani_wants) { sum_no += (1.0f - r.mamdani.score/100.0f); n_no++; }
        r.actuator_confidence = (n_no > 0) ? (sum_no / n_no) : 0.5f;
    }
    if (r.actuator_confidence > 1.0f) r.actuator_confidence = 1.0f;
    if (r.actuator_confidence < 0.0f) r.actuator_confidence = 0.0f;
    r.prediction_text = r.actuator_signal ? "Requiere Riego" : "No Requiere Riego";
    return r;
}
