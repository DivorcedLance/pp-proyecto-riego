// gb_predict.cpp -- GB = init + lr * sum(tree_i.predict(features))
// Implementacion C++ porque los modelos micromlgen son clases C++.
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

// Objetos globales (los arboles son const, pero los Wrappers mantienen
// estado interno minimo). Se construyen una sola vez al iniciar.
static Eloquent::ML::Port::GBTree00 t00;
static Eloquent::ML::Port::GBTree01 t01;
static Eloquent::ML::Port::GBTree02 t02;
static Eloquent::ML::Port::GBTree03 t03;
static Eloquent::ML::Port::GBTree04 t04;
static Eloquent::ML::Port::GBTree05 t05;
static Eloquent::ML::Port::GBTree06 t06;
static Eloquent::ML::Port::GBTree07 t07;
static Eloquent::ML::Port::GBTree08 t08;
static Eloquent::ML::Port::GBTree09 t09;
static Eloquent::ML::Port::GBTree10 t10;
static Eloquent::ML::Port::GBTree11 t11;
static Eloquent::ML::Port::GBTree12 t12;
static Eloquent::ML::Port::GBTree13 t13;
static Eloquent::ML::Port::GBTree14 t14;

float gb_predict(const float *features) {
  constexpr float lr = 0.08f;
  constexpr float init = 0.0f;
  float acc = init;
  acc += lr * t00.predict(const_cast<float*>(features));
  acc += lr * t01.predict(const_cast<float*>(features));
  acc += lr * t02.predict(const_cast<float*>(features));
  acc += lr * t03.predict(const_cast<float*>(features));
  acc += lr * t04.predict(const_cast<float*>(features));
  acc += lr * t05.predict(const_cast<float*>(features));
  acc += lr * t06.predict(const_cast<float*>(features));
  acc += lr * t07.predict(const_cast<float*>(features));
  acc += lr * t08.predict(const_cast<float*>(features));
  acc += lr * t09.predict(const_cast<float*>(features));
  acc += lr * t10.predict(const_cast<float*>(features));
  acc += lr * t11.predict(const_cast<float*>(features));
  acc += lr * t12.predict(const_cast<float*>(features));
  acc += lr * t13.predict(const_cast<float*>(features));
  acc += lr * t14.predict(const_cast<float*>(features));
  return acc;
}
