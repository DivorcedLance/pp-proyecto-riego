"""
Genera headers C para ESP32. Version 4: usa micromlgen que
serializa cada DecisionTree internamente (sin problema de nodos huerfanos).
"""
import os
import json
import pickle
import copy
import numpy as np
from micromlgen import port as mlport

OUT_DIR = os.path.join(os.path.dirname(__file__), 'wokwi_simulacion', 'edge_model')
os.makedirs(OUT_DIR, exist_ok=True)

GB_PATH = 'modelos_guardados1/best_model_Gradient_Boosting_arandano_20260607_084930.pkl'
RF_PATH = 'modelos_guardados1/best_model_Random_Forest_arandano_20260607_084930.pkl'

with open(GB_PATH, 'rb') as f:
    gb_pkg = pickle.load(f)
gb_full  = gb_pkg['model']
gb_scaler = gb_pkg['scaler']
gb_enc    = gb_pkg['label_encoders']
gb_stage  = gb_pkg.get('stage_map', {})
gb_kc     = gb_pkg.get('kc_arandano', {
    'Germinacion': 0.30, 'Desarrollo_Vegetativo': 0.70,
    'Floracion': 1.05,   'Fructificacion': 0.90,
})

with open(RF_PATH, 'rb') as f:
    rf_pkg = pickle.load(f)
rf_full  = rf_pkg['model']

# Poda real colapsando subarboles a hojas con voto mayoritario
def prune_tree_inplace(tree, max_depth):
    t = tree.tree_
    n_nodes = t.node_count
    parent = [-1]*n_nodes
    depth  = [-1]*n_nodes
    stack = [0]
    depth[0] = 0
    while stack:
        n = stack.pop()
        l, r = t.children_left[n], t.children_right[n]
        if l != -1:
            parent[l] = n; depth[l] = depth[n]+1; stack.append(l)
        if r != -1:
            parent[r] = n; depth[r] = depth[n]+1; stack.append(r)

    def subtree_summary(node):
        """Devuelve (valor_agregado, total_samples) del subarbol."""
        if t.children_left[node] == -1:
            return t.value[node].copy(), int(t.n_node_samples[node])
        v_l, n_l = subtree_summary(t.children_left[node])
        v_r, n_r = subtree_summary(t.children_right[node])
        total = n_l + n_r
        if total == 0:
            return t.value[node].copy(), 0
        return (v_l * n_l + v_r * n_r) / total, total

    for n in range(n_nodes):
        if depth[n] >= max_depth and t.children_left[n] != -1:
            v, _ = subtree_summary(n)
            t.children_left[n]  = -1
            t.children_right[n] = -1
            t.value[n] = v
    return tree

# Podar
N_RF, RF_MAX_DEPTH = 5, 5
N_GB, GB_MAX_DEPTH = 15, 3
rf_model = copy.deepcopy(rf_full)
rf_model.estimators_ = rf_model.estimators_[:N_RF]
rf_model.n_estimators = N_RF
for t in rf_model.estimators_:
    prune_tree_inplace(t, RF_MAX_DEPTH)

gb_model = copy.deepcopy(gb_full)
gb_model.estimators_ = gb_model.estimators_[:N_GB]
gb_model.n_estimators = N_GB
for ta in gb_model.estimators_:
    for t in ta:
        prune_tree_inplace(t, GB_MAX_DEPTH)

# Sanity
def build_features(crop, soil, stage, moi, temp, hum):
    sm = gb_stage.get(stage, stage)
    if sm not in gb_enc['seedling'].classes_:
        sm = gb_enc['seedling'].classes_[0]
    ce = gb_enc['crop'].transform([crop])[0]
    se = gb_enc['soil'].transform([soil])[0]
    sse = gb_enc['seedling'].transform([sm])[0]
    hc = min(float(hum), 100.0)
    eto = 0.408 * max(0.0, float(temp) - 2.0) / 25.0 * (1 + float(temp) / 50.0)
    etc = eto * gb_kc.get(sm, 0.70)
    f = np.array([[ce, se, sse, moi, temp, hc, etc,
                   temp/(hc+1), moi*temp, temp**2, hc**2, moi**2,
                   max(0,60-moi), max(0,moi-80), moi*etc, etc/(hc+1)]])
    return gb_scaler.transform(f)

x = build_features('Wheat', 'Sandy Soil', 'Floracion', 30, 27, 62)
print(f"GB pred: {gb_model.predict(x)[0]}  RF pred: {rf_model.predict(x)[0]}")

# === RF con micromlgen ===
print("\nSerializando RF con micromlgen...")
rf_c = mlport(rf_model, classname='RandomForestModel')
rf_h = os.path.join(OUT_DIR, 'rf_model.h')
with open(rf_h, 'w') as f:
    f.write(rf_c)
print(f"  -> {rf_h} ({os.path.getsize(rf_h)} bytes)")

# === GB con micromlgen: cada estimator por separado ===
print("Serializando GB (arboles por separado)...")
init_score = float(gb_model.init_.constant_[0]) if hasattr(gb_model.init_, 'constant_') else 0.0
learning_rate = float(gb_model.learning_rate)
print(f"  init_score={init_score:.4f} learning_rate={learning_rate}")

gb_tree_files = []
for i, ta in enumerate(gb_model.estimators_):
    tree = ta[0] if hasattr(ta, '__len__') else ta
    code = mlport(tree, classname=f'GBTree{i:02d}', return_type='float')
    fp = os.path.join(OUT_DIR, f'gb_tree_{i:02d}.h')
    with open(fp, 'w') as f:
        f.write(code)
    gb_tree_files.append((i, f'gb_tree_{i:02d}.h'))

# master gb_model.h
master_h = os.path.join(OUT_DIR, 'gb_model.h')
with open(master_h, 'w') as f:
    f.write('/* gb_model.h -- GB deserializado para ESP32 */\n')
    f.write(f'/* {len(gb_tree_files)} arboles, lr={learning_rate}, init={init_score} */\n\n')
    f.write('#ifndef GB_MODEL_H\n#define GB_MODEL_H\n\n')
    for _, h in gb_tree_files:
        f.write(f'#include "{h}"\n')
    f.write(f'\n#define GB_N_TREES       {len(gb_tree_files)}\n')
    f.write(f'#define GB_LEARNING_RATE {learning_rate}f\n')
    f.write(f'#define GB_INIT_SCORE    {init_score}f\n\n')
    f.write('float gb_predict(const float *features);\n\n')
    f.write('#endif\n')

# gb_predict.c
gb_c = os.path.join(OUT_DIR, 'gb_predict.c')
with open(gb_c, 'w') as f:
    f.write('/* gb_predict.c */\n#include <math.h>\n')
    for _, h in gb_tree_files:
        f.write(f'#include "{h}"\n')
    f.write('\nfloat gb_predict(const float *features) {\n')
    f.write(f'  float acc = {init_score}f;\n')
    for i, _ in gb_tree_files:
        f.write(f'  acc += {learning_rate}f * predictGBTree{i:02d}(features);\n')
    f.write('  return acc;\n}\n')

# Encodings
enc_table = {
    'crop_classes':     list(gb_enc['crop'].classes_),
    'soil_classes':     list(gb_enc['soil'].classes_),
    'seedling_classes': list(gb_enc['seedling'].classes_),
    'stage_map':        gb_stage,
    'kc_arandano':      gb_kc,
    'scaler_mean':      gb_scaler.mean_.tolist(),
    'scaler_scale':     gb_scaler.scale_.tolist(),
    'feature_order': [
        'crop_enc','soil_enc','seedling_enc',
        'moi','temp','humidity','etc',
        'temp_humidity_ratio','moi_temp_interaction',
        'temp_sq','humidity_sq','moi_sq',
        'moi_deficit','moi_exceso',
        'moi_etc_interaction','etc_humidity_ratio',
    ],
    'gb_n_trees':       len(gb_tree_files),
    'gb_learning_rate': learning_rate,
    'gb_init_score':    init_score,
    'rf_n_trees':       N_RF,
    'rf_max_depth':     RF_MAX_DEPTH,
    'gb_max_depth':     GB_MAX_DEPTH,
}
enc_path = os.path.join(OUT_DIR, 'encodings.json')
with open(enc_path, 'w') as f:
    json.dump(enc_table, f, indent=2, ensure_ascii=False)

print("\nArchivos en wokwi_simulacion/edge_model/:")
total = 0
for fn in sorted(os.listdir(OUT_DIR)):
    p = os.path.join(OUT_DIR, fn)
    sz = os.path.getsize(p)
    total += sz
    print(f"  {fn:30s} {sz:>8} bytes")
print(f"  {'TOTAL':30s} {total:>8} bytes")
