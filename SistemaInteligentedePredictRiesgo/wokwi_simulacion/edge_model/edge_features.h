// edge_features.h
// Ingenieria de features en C (puerto de prepare_features() de app.py).
// 16 features en el orden exacto que esperan rf_model.h y los gb_tree_XX.h:
//   crop_enc, soil_enc, seedling_enc, moi, temp, humidity, etc,
//   temp_humidity_ratio, moi_temp_interaction,
//   temp_sq, humidity_sq, moi_sq,
//   moi_deficit, moi_exceso, moi_etc_interaction, etc_humidity_ratio
#ifndef EDGE_FEATURES_H
#define EDGE_FEATURES_H

#include <Arduino.h>

// Cantidad total de features (debe coincidir con el orden de
// entrenamiento; ver encodings.json -> feature_order).
static const int N_FEATURES = 16;

// Etapas validas del arandano (4), en el mismo orden que el LabelEncoder
// del modelo. seedling_classes = ["Desarrollo_Vegetativo","Floracion",
// "Fructificacion","Germinacion"].
enum ArandanoStage : int {
    STAGE_DESARROLLO_VEGETATIVO = 0,
    STAGE_FLORACION            = 1,
    STAGE_FRUCTIFICACION       = 2,
    STAGE_GERMINACION          = 3,
    N_STAGES = 4
};

// Kc FAO-56 por etapa (arandano alto, costa de Lima)
struct KcTable { ArandanoStage stage; float kc; };
static const KcTable KC_ARANDANO[] = {
    {STAGE_DESARROLLO_VEGETATIVO, 0.70f},
    {STAGE_FLORACION,            1.05f},
    {STAGE_FRUCTIFICACION,       0.90f},
    {STAGE_GERMINACION,          0.30f},
};

// Mapas externos -> internos (mismos que STAGE_MAP del .pkl)
static const char* const STAGE_MAP_GERMIN[]   = {"Germination", "Seedling Stage"};
static const char* const STAGE_MAP_VEG[]     = {"Vegetative Growth / Root or Tuber Development"};
static const char* const STAGE_MAP_FLORA[]   = {"Flowering", "Pollination"};
static const char* const STAGE_MAP_FRUIT[]   = {"Fruit/Grain/Bulb Formation", "Maturation", "Harvest"};

// Scaler (StandardScaler). Media y desviacion en el mismo orden de
// feature_order. Cargados desde el .pkl via generate_edge_model.py.
struct Scaler {
    float mean[N_FEATURES];
    float scale[N_FEATURES];
};

// Media y scale del modelo arandano (best_model_Gradient_Boosting).
// Generados por generate_edge_model.py.
extern const Scaler SCALER;

// Encoding para los LabelEncoders (mismo orden que .classes_).
//   crop:      Carrot, Chilli, Potato, Tomato, Wheat  -> 0..4
//   soil:      Alluvial, Black, Chalky, Clay, Loam, Red, Sandy  -> 0..6
//   seedling:  Desarrollo_Vegetativo, Floracion, Fructificacion, Germinacion  -> 0..3
int encode_crop(const char* crop);
int encode_soil(const char* soil);
int encode_seedling(const char* stage_external);

// ETc (Hargreaves-Samani simplificado * Kc FAO-56) -- mismo calculo que
// app.py:calcular_etc().
float calc_etc(float temp, ArandanoStage stage);

// Construye el vector de 16 features (orden del scaler) y los escala.
// Devuelve el vector listo para pasar a rf_model.predict() / gb_predict().
void build_features(int crop_enc, int soil_enc, int seedling_enc,
                   float moi, float temp, float humidity, ArandanoStage stage,
                   float features_out[N_FEATURES]);

#endif
