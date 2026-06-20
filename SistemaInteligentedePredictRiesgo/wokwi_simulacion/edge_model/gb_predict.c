/* gb_predict.c */
#include <math.h>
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

float gb_predict(const float *features) {
  float acc = 0.0f;
  acc += 0.08f * predictGBTree00(features);
  acc += 0.08f * predictGBTree01(features);
  acc += 0.08f * predictGBTree02(features);
  acc += 0.08f * predictGBTree03(features);
  acc += 0.08f * predictGBTree04(features);
  acc += 0.08f * predictGBTree05(features);
  acc += 0.08f * predictGBTree06(features);
  acc += 0.08f * predictGBTree07(features);
  acc += 0.08f * predictGBTree08(features);
  acc += 0.08f * predictGBTree09(features);
  acc += 0.08f * predictGBTree10(features);
  acc += 0.08f * predictGBTree11(features);
  acc += 0.08f * predictGBTree12(features);
  acc += 0.08f * predictGBTree13(features);
  acc += 0.08f * predictGBTree14(features);
  return acc;
}
