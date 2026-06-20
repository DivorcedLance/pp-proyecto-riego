/* gb_model.h -- GB deserializado para ESP32 */
/* 15 arboles, lr=0.08, init=0.0 */

#ifndef GB_MODEL_H
#define GB_MODEL_H

#include "gb_tree_00.h"
#include "gb_tree_01.h"
#include "gb_tree_02.h"
#include "gb_tree_03.h"
#include "gb_tree_04.h"
#include "gb_tree_05.h"
#include "gb_tree_06.h"
#include "gb_tree_07.h"
#include "gb_tree_08.h"
#include "gb_tree_09.h"
#include "gb_tree_10.h"
#include "gb_tree_11.h"
#include "gb_tree_12.h"
#include "gb_tree_13.h"
#include "gb_tree_14.h"

#define GB_N_TREES       15
#define GB_LEARNING_RATE 0.08f
#define GB_INIT_SCORE    0.0f

float gb_predict(const float *features);

#endif
