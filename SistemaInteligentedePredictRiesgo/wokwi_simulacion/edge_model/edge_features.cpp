// edge_features.cpp -- implementacion
#include "edge_features.h"
#include <string.h>
#include <math.h>

// Scaler exportado del modelo arandano (16 features, mismo orden que
// feature_order en encodings.json). Hardcodeado para evitar JSON parser
// en ESP32.
const Scaler SCALER = {
    .mean  = { 2.44939725f, 3.62956733f, 1.68404822f, 41.75908794f,
               28.31782076f, 67.11036352f, 0.49203081f, 0.58278539f,
               1249.34950005f, 895.96420895f, 5046.84571535f, 2478.80515840f,
               23.19409401f, 1.33090365f, 22.12417089f, 0.01089561f },
    .scale = { 1.49577634f, 1.90577021f, 1.13126706f, 27.11058342f,
               9.69872343f, 23.30332216f, 0.34385161f, 0.54118510f,
               1035.12047123f, 571.14574435f, 2823.78264655f, 2688.87838844f,
               19.85126892f, 4.11028316f, 24.70439817f, 0.01407584f },
};

// Clases (orden de los LabelEncoders en el .pkl)
static const char* const CROP_CLASSES[]   = {"Carrot","Chilli","Potato","Tomato","Wheat"};
static const char* const SOIL_CLASSES[]   = {"Alluvial Soil","Black Soil","Chalky Soil","Clay Soil",
                                             "Loam Soil","Red Soil","Sandy Soil"};
static const char* const STAGE_CLASSES[]  = {"Desarrollo_Vegetativo","Floracion","Fructificacion","Germinacion"};

static int find_idx(const char* const* arr, int n, const char* s) {
    for (int i = 0; i < n; i++) {
        if (strcmp(arr[i], s) == 0) return i;
    }
    // fallback: match parcial case-insensitive
    for (int i = 0; i < n; i++) {
        if (strstr(arr[i], s) || strstr(s, arr[i])) return i;
    }
    return 0;
}

int encode_crop(const char* crop) {
    return find_idx(CROP_CLASSES,  sizeof(CROP_CLASSES)/sizeof(char*),  crop);
}
int encode_soil(const char* soil) {
    return find_idx(SOIL_CLASSES,  sizeof(SOIL_CLASSES)/sizeof(char*),  soil);
}
int encode_seedling(const char* stage_external) {
    // Mapea nombres del firmware / formularios a las 4 etapas del arandano
    // (mismo STAGE_MAP del .pkl). Como las externas son variadas,
    // simplificamos con match parcial.
    if (strstr(stage_external, "Germin") || strstr(stage_external, "Seedling")) return STAGE_GERMINACION;
    if (strstr(stage_external, "Veget") || strstr(stage_external, "Root")   ||
        strstr(stage_external, "Tuber") || strstr(stage_external, "Develop")) return STAGE_DESARROLLO_VEGETATIVO;
    if (strstr(stage_external, "Flower") || strstr(stage_external, "Pollin") ||
        strstr(stage_external, "Florac")) return STAGE_FLORACION;
    if (strstr(stage_external, "Fruit") || strstr(stage_external, "Grain")  ||
        strstr(stage_external, "Bulb")  || strstr(stage_external, "Matur")  ||
        strstr(stage_external, "Harv")  || strstr(stage_external, "Fructi")) return STAGE_FRUCTIFICACION;
    return STAGE_FLORACION;  // default razonable
}

float calc_etc(float temp, ArandanoStage stage) {
    // Hargreaves-Samani simplificado (mismo que app.py:calcular_etc)
    float t = temp;
    float eto = 0.408f * fmaxf(0.0f, t - 2.0f) / 25.0f * (1.0f + t / 50.0f);
    float kc = 0.70f;
    for (size_t i = 0; i < sizeof(KC_ARANDANO)/sizeof(KcTable); i++) {
        if (KC_ARANDANO[i].stage == stage) { kc = KC_ARANDANO[i].kc; break; }
    }
    float etc = eto * kc;
    if (etc < 0) etc = 0;
    return etc;
}

void build_features(int crop_enc, int soil_enc, int seedling_enc,
                    float moi, float temp, float humidity, ArandanoStage stage,
                    float out[N_FEATURES]) {
    // Limites de seguridad (mismo que app.py:api_iot_sensor_data)
    if (moi < 0)        moi = 0;
    if (moi > 100)      moi = 100;
    if (temp < 0)       temp = 0;
    if (temp > 50)      temp = 50;
    if (humidity < 0)   humidity = 0;
    if (humidity > 100) humidity = 100;

    float hum = humidity;
    float etc = calc_etc(temp, stage);

    float raw[N_FEATURES] = {
        (float)crop_enc, (float)soil_enc, (float)seedling_enc,
        moi, temp, hum, etc,
        temp / (hum + 1.0f),
        moi * temp,
        temp * temp,
        hum * hum,
        moi * moi,
        fmaxf(0.0f, 60.0f - moi),
        fmaxf(0.0f, moi - 80.0f),
        moi * etc,
        etc / (hum + 1.0f),
    };
    // Estandarizar: out = (raw - mean) / scale
    for (int i = 0; i < N_FEATURES; i++) {
        out[i] = (raw[i] - SCALER.mean[i]) / SCALER.scale[i];
    }
}
