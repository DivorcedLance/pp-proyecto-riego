/**
 * =============================================================================
 *  Wokwi — Firmware ESP32 (nodo sensor + actuador)
 *  Sistema Inteligente de Riego — Vaccinium corymbosum (Arandano alto)
 *  UNMSM — Practicas Pre Profesionales · Grupo 2
 *
 *  Sensores:
 *    - DHT22        -> temperatura (C) y humedad relativa (%)
 *    - Potenciometro -> emula SEN0193 v1.2 (MOI 0-100%)
 *
 *  Actuadores:
 *    - Modulo rele 1ch -> conmuta electrovalvula solenoide
 *    - LED indicador  -> estado visual del rele
 *    - Buzzer         -> alerta breve al regar
 *    - LCD I2C 20x4   -> telemetria local
 *
 *  Backend Flask (logging + segunda opinion):
 *    POST /api/iot/sensor-data
 *    POST /api/iot/heartbeat
 *
 *  ARQUITECTURA (segun readme.md / diagrama.tex / diagnostico.md):
 *    EDGE AI es la fuente primaria de decision (RF + GB + Mamdani 22 reglas).
 *    La nube recibe la lectura + desglose + decision_local para
 *    logging/dashboard y devuelve su propia opinion (cloud_opinion) que
 *    queda registrada pero NO se aplica al rele. Esto cumple con
 *    "latencia <500ms independientemente de la disponibilidad de internet".
 * =============================================================================
 */

#include <WiFi.h>
#include <HTTPClient.h>
#include <ArduinoJson.h>
#include <DHT.h>                  // Adafruit DHT sensor library
#include <Adafruit_Sensor.h>
#include <LiquidCrystal.h>

// === Edge AI on-device (TinyML) ===
// Random Forest + Gradient Boosting (suma de arboles) + Mamdani 22 reglas.
// Generados por generate_edge_model.py. Prediccion en <5 ms, sin red.
#include "edge_model/edge_features.h"
#include "edge_model/edge_mamdani.h"
#include "edge_model/edge_ai.h"
// arduino-cli no compila subdirectorios: inlineamos los .cpp aqui
#include "edge_model/edge_features.cpp"
#include "edge_model/edge_mamdani.cpp"
#include "edge_model/edge_ai.cpp"
#include "edge_model/gb_predict.cpp"

// =============================================================================
//  DEBUG / DIAGNOSTICO
// =============================================================================
#define DEBUG_FW 1

#if DEBUG_FW
  #define DBG_PRINT(...)    Serial.printf(__VA_ARGS__)
  #define DBG_PRINTLN(s)    Serial.println(s)
#else
  #define DBG_PRINT(...)    do {} while (0)
  #define DBG_PRINTLN(s)    do {} while (0)
#endif

#ifndef ARDUINOJSON_VERSION
  #define ARDUINOJSON_VERSION "n/a"
#endif
#ifndef ARDUINOJSON_VERSION_MAJOR
  #define ARDUINOJSON_VERSION_MAJOR 0
#endif
#ifndef DHT_LOADED
  #define DHT_LOADED "1.4.7 (library.properties)"
#endif

const char* WIFI_SSID     = "Wokwi-GUEST";
const char* WIFI_PASSWORD = "";

// -----------------------------------------------------------------------------
// API_BASE -- URL del backend Flask (via localtunnel).
// -----------------------------------------------------------------------------
const char* API_BASE = "https://evil-lions-flash.loca.lt";

const char* NODE_ID          = "ESP32_WOKWI_01";
const char* NODE_CROP        = "Wheat";
const char* NODE_SOIL        = "Sandy Soil";
const char* NODE_SEEDLING    = "Floracion";
const char* FIRMWARE_VERSION = "wokwi-2.1.0-edge-primary";

constexpr uint8_t  PIN_DHT       = 4;
constexpr uint8_t  PIN_MOI_POT   = 34;
constexpr uint8_t  PIN_RELAY     = 26;
constexpr uint8_t  PIN_BUZZER    = 25;

constexpr uint8_t  PIN_LCD_RS    = 16;
constexpr uint8_t  PIN_LCD_E     = 17;
constexpr uint8_t  PIN_LCD_D4    = 18;
constexpr uint8_t  PIN_LCD_D5    = 19;
constexpr uint8_t  PIN_LCD_D6    = 21;
constexpr uint8_t  PIN_LCD_D7    = 22;

constexpr uint16_t SENSOR_PERIOD_MS = 5000;
constexpr uint32_t HEARTBEAT_MS     = 30000;

DHT dht(PIN_DHT, DHT22);
LiquidCrystal lcd(PIN_LCD_RS, PIN_LCD_E, PIN_LCD_D4, PIN_LCD_D5, PIN_LCD_D6, PIN_LCD_D7);

// -----------------------------------------------------------------------------
//  Estado del EDGE AI (decision local -- fuente primaria)
// -----------------------------------------------------------------------------
static int      edgeRFSignal     = 0;
static int      edgeGBSignal     = 0;
static float    edgeGBLogodds    = 0.0f;
static float    edgeMamdaniScore = 0.0f;
static const char* edgeMamdaniLabel = "---";
static int      edgeVotesYes     = 0;

// Decision final aplicada al rele (siempre del edge AI).
// Variable NO static: la usa lcdRenderLive() declarada mas abajo.
int lastActuatorSignal = 0;

// -----------------------------------------------------------------------------
//  Estado de la NUBE (logging + segunda opinion, NO se aplica al rele)
// -----------------------------------------------------------------------------
// "edge"   = la decision final la tomo el edge AI local (caso normal).
// "cloud"  = el edge AI fallo y se uso la opinion de la nube (raro).
// "edge_fail" = sin decision valida.
static const char* decisionSource = "edge_fail";
// Senal devuelta por el backend (solo para mostrar en dashboard):
static int   cloudOpinionSignal = 0;
static float cloudOpinionConf   = 0.0f;
static bool  cloudOpinionValid  = false;

// -----------------------------------------------------------------------------
//  Estado de la conexion al backend
// -----------------------------------------------------------------------------
static uint32_t lastBackendOkMs   = 0;
static bool     backendEverOk     = false;
static int      backendFailStreak   = 0;
static uint32_t backendBackoffUntil  = 0;
constexpr int   BACKEND_MAX_FAILS   = 3;
constexpr uint32_t BACKEND_BACKOFF_MS = 60000UL;

bool backendAvailable() {
  if (WiFi.status() != WL_CONNECTED) return false;
  if ((int32_t)(millis() - backendBackoffUntil) < 0) return false;
  return true;
}
void noteBackendResult(bool ok) {
  if (ok) {
    backendFailStreak = 0;
    lastBackendOkMs  = millis();
    backendEverOk    = true;
    return;
  }
  if (++backendFailStreak >= BACKEND_MAX_FAILS) {
    backendBackoffUntil = millis() + BACKEND_BACKOFF_MS;
    DBG_PRINT("[BACKEND] %d fallos seguidos -> backoff %lus\n",
              backendFailStreak, BACKEND_BACKOFF_MS/1000);
  }
}

float  lastValidTemp       = NAN;
float  lastValidHum        = NAN;
unsigned long bootMs        = 0;
unsigned long lastSensorMs  = 0;
unsigned long lastHeartbeat = 0;

String makeTimestamp() {
  unsigned long ms = (millis() - bootMs) / 1000;
  unsigned long d  = ms / 86400UL;
  unsigned long h  = (ms / 3600UL) % 24UL;
  unsigned long m  = (ms / 60UL)   % 60UL;
  unsigned long s  = ms % 60UL;
  char buf[24];
  snprintf(buf, sizeof(buf), "1970-01-%02luT%02lu:%02lu:%02luZ", d + 1, h, m, s);
  return String(buf);
}

void lcdPrint(const char* l1, const char* l2 = "", const char* l3 = "", const char* l4 = "") {
  lcd.clear();
  lcd.setCursor(0, 0); lcd.print(l1);
  if (l2[0]) { lcd.setCursor(0, 1); lcd.print(l2); }
  if (l3[0]) { lcd.setCursor(0, 2); lcd.print(l3); }
  if (l4[0]) { lcd.setCursor(0, 3); lcd.print(l4); }
  DBG_PRINT("[LCD] '%s' | '%s' | '%s' | '%s'\n", l1, l2, l3, l4);
}

// Render fijo de 4 filas. SIEMPRE muestra la lectura en fila 1.
//   Fila 1: MOI:55% T:25C H:60%*    (* = backend OK, . = offline)
//   Fila 2: RELE: ON  (o RELE: OFF)
//   Fila 3: SOURCE: EDGE  (decision tomada por RF+GB+Mamdani en el ESP32)
//   Fila 4: VOTOS 1/3 regar       (desglose: RF + GB + Mamdani, OR de los 3)
//
// Segun la documentacion (readme.md, diagrama.tex, diagnostico.md CRITICO 3):
//   "Edge AI es la fuente primaria de decision, independientemente de la
//    disponibilidad de conectividad a internet." -- por eso siempre dice
//    "SOURCE EDGE" cuando el edge AI decidio. La nube solo recibe datos
//    + desglose para logging/dashboard y devuelve su propia opinion que
//    queda registrada pero NO se aplica al rele.
void lcdRenderLive(float moi, float temp, float hum) {
  char l1[21], l2[21], l3[21], l4[21];

  // Fila 1: lectura + indicador de conexion (esquina superior derecha).
  // '*' = backend respondio en los ultimos 30 s.
  // '.' = sin conexion al backend (edge sigue decidiendo local).
  // Formato exacto 20 chars: "MOI:55% T:25C H:60%*"
  bool online = backendEverOk && ((int32_t)(millis() - lastBackendOkMs) < 30000);
  char linkChar = online ? '*' : '.';
  snprintf(l1, sizeof(l1), "MOI:%2.0f%% T:%2.0fC H:%2.0f%%%c",
           moi, temp, hum, linkChar);

  // Fila 2: estado del rele (lo que se esta aplicando AHORA).
  // El rele lo maneja el edge AI -- refleja la decision final aplicada.
  snprintf(l2, sizeof(l2), "RELE: %s", lastActuatorSignal ? "ON " : "OFF");

  // Fila 3: fuente de la decision.
  //  - "SOURCE EDGE"    -- caso normal: el edge AI (RF+GB+Mamdani) decidio.
  //  - "SOURCE CLOUD"   -- raro: edge AI fallo, se uso la opinion del backend.
  //  - "SOURCE FALLO"   -- sin decision valida (edge fallo y no hay nube).
  if (strcmp(decisionSource, "edge") == 0) {
    snprintf(l3, sizeof(l3), "SOURCE EDGE   ");
  } else if (strcmp(decisionSource, "cloud") == 0) {
    snprintf(l3, sizeof(l3), "SOURCE CLOUD  ");
  } else {
    snprintf(l3, sizeof(l3), "SOURCE FALLO  ");
  }

  // Fila 4: desglose de votos del edge (RF + GB + Mamdani).
  // Cualquier modelo que diga "regar" cuenta. Si los 3 estan de acuerdo
  // en 0 -> no regar. Si 1+ dicen regar -> regar.
  snprintf(l4, sizeof(l4), "VOTOS %d/3 regar", edgeVotesYes);

  lcd.clear();
  lcd.setCursor(0, 0); lcd.print(l1);
  lcd.setCursor(0, 1); lcd.print(l2);
  lcd.setCursor(0, 2); lcd.print(l3);
  lcd.setCursor(0, 3); lcd.print(l4);
  DBG_PRINT("[LCD] '%s' | '%s' | '%s' | '%s'\n", l1, l2, l3, l4);
}

void applyActuator(int signal) {
  bool on = (signal == 1);
  digitalWrite(PIN_RELAY, on ? LOW : HIGH);
  lastActuatorSignal = signal;
  if (on) {
    tone(PIN_BUZZER, 2000, 120);
  }
}

void connectWifi() {
  lcdPrint("Conectando WiFi", WIFI_SSID);
  DBG_PRINTLN("[WiFi] iniciando STA...");
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  uint8_t tries = 0;
  while (WiFi.status() != WL_CONNECTED && tries < 40) {
    delay(250);
    tries++;
    if (tries % 4 == 0) DBG_PRINT(".");
  }
  DBG_PRINTLN("");
  if (WiFi.status() == WL_CONNECTED) {
    DBG_PRINT("[WiFi] conectado, IP=%s RSSI=%d\n",
              WiFi.localIP().toString().c_str(), WiFi.RSSI());
    lcdPrint("WiFi OK", WiFi.localIP().toString().c_str(), "Init sensores...");
  } else {
    DBG_PRINT("[WiFi] NO conectado tras %d intentos (status=%d)\n", tries, (int)WiFi.status());
    lcdPrint("WiFi FAIL", "modo offline", "Init sensores...");
  }
}

float readMoiPercent() {
  int raw = analogRead(PIN_MOI_POT);
  float pct = (raw / 4095.0f) * 100.0f;
  if (pct < 0)   pct = 0;
  if (pct > 100) pct = 100;
  return pct;
}

bool readDhtRobust(float& outTemp, float& outHum) {
  outTemp = NAN;
  outHum  = NAN;
  for (int i = 0; i < 6; i++) {
    float t = dht.readTemperature();
    float h = dht.readHumidity();
    if (!isnan(t) && !isnan(h)) {
      outTemp = t;
      outHum  = h;
      lastValidTemp = t;
      lastValidHum  = h;
      return true;
    }
    DBG_PRINT("[DHT] intento %d fallo: t=%.1f h=%.1f\n", i+1, t, h);
    delay(250);
  }
  return false;
}

// POST al backend: envia la lectura + desglose del edge AI + decision local.
// El backend registra todo y devuelve su propia opinion (cloud_opinion)
// que se queda como dato informativo (NO se aplica al rele).
// Devuelve true si el backend respondio 200, false en caso contrario.
bool postSensorData(float moi, float temp, float humidity,
                    int localSignal, float localConf, const char* localText) {
  if (!backendAvailable()) {
    DBG_PRINTLN("[HTTP] skip sensor-data: backend no disponible (backoff)");
    return false;
  }

  StaticJsonDocument<512> doc;
  doc["moi"]             = moi;
  doc["temp"]            = temp;
  doc["humidity"]        = humidity;
  doc["node_id"]         = NODE_ID;
  doc["crop_id"]         = NODE_CROP;
  doc["soil_type"]       = NODE_SOIL;
  doc["seedling_stage"]  = NODE_SEEDLING;
  doc["timestamp"]       = makeTimestamp();
  // === Decision del edge AI (fuente primaria segun docs) ===
  doc["edge_signal"]     = localSignal;
  doc["edge_confidence"] = localConf;
  doc["edge_source"]     = "rf+gb+mamdani";
  doc["edge_text"]       = localText;
  // Desglose por modelo (RF + GB + Mamdani)
  doc["edge_rf_signal"]     = edgeRFSignal;
  doc["edge_gb_signal"]     = edgeGBSignal;
  doc["edge_gb_logodds"]    = edgeGBLogodds;
  doc["edge_mamdani_score"] = edgeMamdaniScore;
  doc["edge_mamdani_label"] = edgeMamdaniLabel;
  doc["edge_mamdani_signal"]= (edgeMamdaniScore >= 50.0f) ? 1 : 0;
  doc["edge_votes_yes"]     = edgeVotesYes;

  String body;
  serializeJson(doc, body);
  DBG_PRINT("[HTTP] POST %s body=%s\n", "/api/iot/sensor-data", body.c_str());

  HTTPClient http;
  String url = String(API_BASE) + "/api/iot/sensor-data";
  http.begin(url);
  http.addHeader("Content-Type", "application/json");
  http.addHeader("bypass-tunnel-reminder", "1");
  http.setTimeout(1200);
  int code = http.POST(body);
  String resp = (code > 0) ? http.getString() : "";
  http.end();

  bool ok = (code == 200);
  noteBackendResult(ok);
  DBG_PRINT("[HTTP] POST sensor-data -> HTTP %d resp='%s'\n", code, resp.c_str());
  if (!ok) return false;

  // Parsear la opinion de la nube (informativa, no se aplica al rele).
  StaticJsonDocument<512> resp_doc;
  if (!deserializeJson(resp_doc, resp)) {
    cloudOpinionSignal = resp_doc["actuator_signal"] | 0;
    cloudOpinionConf   = resp_doc["confidence"]      | 0.0f;
    cloudOpinionValid  = true;
    DBG_PRINT("[CLOUD_OPINION] sig=%d conf=%.2f (no se aplica)\n",
              cloudOpinionSignal, cloudOpinionConf);
  } else {
    cloudOpinionValid = false;
  }
  return true;
}

bool postHeartbeat() {
  if (WiFi.status() != WL_CONNECTED) {
    DBG_PRINTLN("[HTTP] POST heartbeat skip: WiFi no conectado");
    return false;
  }
  StaticJsonDocument<192> doc;
  doc["node_id"]          = NODE_ID;
  doc["firmware_version"] = FIRMWARE_VERSION;
  doc["uptime_s"]         = (millis() - bootMs) / 1000;
  String body; serializeJson(doc, body);

  HTTPClient http;
  String url = String(API_BASE) + "/api/iot/heartbeat";
  http.begin(url);
  http.addHeader("Content-Type", "application/json");
  http.addHeader("bypass-tunnel-reminder", "1");
  http.setTimeout(1200);
  int code = http.POST(body);
  http.end();
  DBG_PRINT("[HTTP] POST heartbeat -> HTTP %d\n", code);
  return code == 200;
}

bool pingBackend(int& outHttpCode, String& outBody) {
  outHttpCode = -1;
  outBody = "";
  if (WiFi.status() != WL_CONNECTED) {
    DBG_PRINTLN("[ping] skip: WiFi no conectado");
    return false;
  }
  StaticJsonDocument<192> doc;
  doc["node_id"]          = NODE_ID;
  doc["firmware_version"] = FIRMWARE_VERSION;
  doc["uptime_s"]         = (millis() - bootMs) / 1000;
  String body; serializeJson(doc, body);

  HTTPClient http;
  String url = String(API_BASE) + "/api/iot/heartbeat";
  http.begin(url);
  http.addHeader("Content-Type", "application/json");
  http.addHeader("bypass-tunnel-reminder", "1");
  http.setTimeout(1200);
  int code = http.POST(body);
  outBody = (code > 0) ? http.getString() : "";
  http.end();
  outHttpCode = code;
  noteBackendResult(code == 200);
  DBG_PRINT("[ping] POST %s -> HTTP %d body='%s'\n", url.c_str(), code, outBody.c_str());
  return (code == 200);
}

void showBackendStatusOnLcd(bool ok, int httpCode, const String& body) {
  char l1[21], l2[21], l3[21], l4[21];
  if (WiFi.status() != WL_CONNECTED) {
    snprintf(l1, sizeof(l1), "WiFi FAIL");
    snprintf(l2, sizeof(l2), "Wokwi-GUEST?");
    snprintf(l3, sizeof(l3), "status=%d", (int)WiFi.status());
    snprintf(l4, sizeof(l4), "http=%d", httpCode);
  } else if (ok) {
    snprintf(l1, sizeof(l1), "Backend OK");
    snprintf(l2, sizeof(l2), "HTTP %d", httpCode);
    snprintf(l3, sizeof(l3), "%s", API_BASE);
    snprintf(l4, sizeof(l4), NODE_ID);
  } else {
    snprintf(l1, sizeof(l1), "Backend NO");
    snprintf(l2, sizeof(l2), "HTTP %d", httpCode);
    snprintf(l3, sizeof(l3), "%s", API_BASE);
    String shortBody = body.substring(0, 20);
    snprintf(l4, sizeof(l4), "%s", shortBody.c_str());
  }
  lcdPrint(l1, l2, l3, l4);
}

void setup() {
  Serial.begin(115200);
  delay(2000);
  bootMs = millis();

  Serial.println();
  Serial.println("=== WOKWI SERIAL MONITOR TEST ===");
  Serial.println("Si lees esto, el monitor esta enganchado.");
  Serial.println("=================================");

  DBG_PRINTLN("");
  DBG_PRINTLN("==================================================");
  DBG_PRINTLN(" Sistema Inteligente de Riego -- BOOT (v2.1)");
  DBG_PRINTLN("==================================================");
  DBG_PRINT(" ESP32 SDK     : %s\n", ESP.getSdkVersion());
  DBG_PRINT(" Arduino core  : %d.%d.%d\n", ESP_ARDUINO_VERSION_MAJOR, ESP_ARDUINO_VERSION_MINOR, ESP_ARDUINO_VERSION_PATCH);
  DBG_PRINT(" ArduinoJson   : %s (major=%d)\n", ARDUINOJSON_VERSION, (int)ARDUINOJSON_VERSION_MAJOR);
  DBG_PRINT(" DHT (Adafruit): %s\n", DHT_LOADED);
  DBG_PRINT(" LiquidCrystal : estandar Arduino\n");
  DBG_PRINT(" Edge AI       : RF(5 trees,d=5) + GB(15 trees,d=3) + Mamdani(22 reglas)\n");
  DBG_PRINT(" Arquitectura  : EDGE PRIMARY -- cloud solo recibe + opina\n");
  DBG_PRINT(" NODE_ID       : %s\n", NODE_ID);
  DBG_PRINT(" Firmware ver  : %s\n", FIRMWARE_VERSION);
  DBG_PRINTLN("--------------------------------------------------");
  DBG_PRINT(" LCD pins RS,E,D4..D7 = %d,%d,%d,%d,%d,%d\n",
            PIN_LCD_RS, PIN_LCD_E, PIN_LCD_D4, PIN_LCD_D5, PIN_LCD_D6, PIN_LCD_D7);
  DBG_PRINT(" DHT pin=%d  MOI pot=%d  Relay=%d  Buzzer=%d\n",
            PIN_DHT, PIN_MOI_POT, PIN_RELAY, PIN_BUZZER);
  DBG_PRINTLN("--------------------------------------------------");

  pinMode(PIN_RELAY,  OUTPUT);
  pinMode(PIN_BUZZER, OUTPUT);
  digitalWrite(PIN_RELAY, HIGH);
  DBG_PRINTLN("[OK] pinMode(PIN_RELAY/PIN_BUZZER) + relay HIGH");

  dht.begin();
  delay(2000);
  DBG_PRINTLN("[OK] dht.begin() (Adafruit DHT22) + 2s warm-up");

  // === Self-test del edge AI ===
  {
    int ce = encode_crop(NODE_CROP);
    int se = encode_soil(NODE_SOIL);
    int sse = encode_seedling(NODE_SEEDLING);
    ArandanoStage stage = (ArandanoStage)sse;
    EdgeAIResult t1 = edge_ai_predict(ce, se, sse, stage, 25.0f, 25.0f, 55.0f);
    DBG_PRINT("[SELFTEST] seco(moi=25,T=25,H=55) -> sig=%d  conf=%.2f  '%s'  (RF=%d GB=%d Mam=%.0f)\n",
              t1.actuator_signal, t1.actuator_confidence, t1.prediction_text,
              t1.ml_signal, t1.gb_signal, t1.mamdani.score);
    EdgeAIResult t2 = edge_ai_predict(ce, se, sse, stage, 70.0f, 22.0f, 60.0f);
    DBG_PRINT("[SELFTEST] optimo(moi=70,T=22,H=60) -> sig=%d  conf=%.2f  '%s'  (RF=%d GB=%d Mam=%.0f)\n",
              t2.actuator_signal, t2.actuator_confidence, t2.prediction_text,
              t2.ml_signal, t2.gb_signal, t2.mamdani.score);
    if (t2.actuator_signal != 0) {
      DBG_PRINTLN("[SELFTEST] WARNING: suelo optimo dispara riego -- modelos mal calibrados");
    }
  }
  DBG_PRINTLN("[OK] edge_ai_predict() self-test completado");

  float tInit = NAN, hInit = NAN;
  if (readDhtRobust(tInit, hInit)) {
    DBG_PRINT("[DHT] primera lectura OK: t=%.1f h=%.1f\n", tInit, hInit);
  } else {
    DBG_PRINTLN("[DHT] primera lectura FALLO (sera reintentado en loop)");
  }

  lcd.begin(20, 4);
  delay(100);
  lcdPrint("LCD OK 20x4", "init OK", __DATE__, __TIME__);
  DBG_PRINTLN("[OK] lcd.begin(20, 4)");

  connectWifi();
  DBG_PRINTLN("[OK] connectWifi() -> done");

  int pingCode = -1;
  String pingBody = "";
  bool pingOk  = pingBackend(pingCode, pingBody);
  showBackendStatusOnLcd(pingOk, pingCode, pingBody);
  delay(2500);

  DBG_PRINTLN("[OK] setup() completo. Entrando a loop().");
}

void loop() {
  unsigned long now = millis();

  if (now - lastSensorMs >= SENSOR_PERIOD_MS) {
    lastSensorMs = now;
    float t   = NAN, h = NAN;
    bool  dhtOk = readDhtRobust(t, h);
    float moi = readMoiPercent();

    if (!dhtOk) {
      if (!isnan(lastValidTemp) && !isnan(lastValidHum)) {
        t = lastValidTemp;
        h = lastValidHum;
        DBG_PRINT("[DHT] reusando ultimo valor OK: t=%.1f h=%.1f\n", t, h);
      } else {
        lcdPrint("DHT sin lectura", "esperando sensor", "Wokwi + core 3.x", "skip pred");
        DBG_PRINTLN("[DHT] sin lectura valida previa, saltando prediccion");
        return;
      }
    }

    DBG_PRINT("[loop] DHT t=%.1f h=%.1f moi=%.1f\n", t, h, moi);

    // === 1) EDGE AI: inferencia LOCAL (RF + GB + Mamdani) ===
    // Fuente PRIMARIA de decision segun la documentacion (CRITICO 3).
    // Se ejecuta SIEMPRE en <5 ms, sin red. La nube NO decide.
    int   ce = encode_crop(NODE_CROP);
    int   se = encode_soil(NODE_SOIL);
    int   sse = encode_seedling(NODE_SEEDLING);
    ArandanoStage stage = (ArandanoStage)sse;
    EdgeAIResult ai = edge_ai_predict(ce, se, sse, stage, moi, t, h);

    int mamdaniWants = (ai.mamdani.score >= 50.0f) ? 1 : 0;
    edgeRFSignal      = ai.ml_signal;
    edgeGBSignal      = ai.gb_signal;
    edgeGBLogodds     = ai.gb_logodds;
    edgeMamdaniScore  = ai.mamdani.score;
    edgeMamdaniLabel  = ai.mamdani.label;
    edgeVotesYes      = ai.ml_signal + ai.gb_signal + mamdaniWants;

    DBG_PRINT("[EDGE] RF=%d(%.2f) GB=%.2f->%d  Mam=%.1f(%s, %d reglas)  FINAL=%d conf=%.2f\n",
              ai.ml_signal, ai.ml_confidence, ai.gb_logodds, ai.gb_signal,
              ai.mamdani.score, ai.mamdani.label, ai.mamdani.n_rules_active,
              ai.actuator_signal, ai.actuator_confidence);

    // === 2) APLICAR decision del edge AI al rele ===
    // Esto es la fuente primaria: el rele se activa/desactiva segun
    // lo que decidio el edge AI local, NO segun lo que diga la nube.
    applyActuator(ai.actuator_signal);
    decisionSource = "edge";

    // === 3) POST a la nube: solo logging + recibir opinion ===
    // Mandamos lectura + desglose + decision local. La nube corre su
    // propio GB (200 trees, lr=0.08) + Mamdani y devuelve SU opinion,
    // que se registra como "cloud_opinion" pero NO se aplica al rele.
    if (backendAvailable()) {
      bool postOk = postSensorData(moi, t, h,
                                   ai.actuator_signal, ai.actuator_confidence,
                                   ai.prediction_text);
      if (postOk && cloudOpinionValid) {
        // Loggeo: comparamos edge vs nube para visibilidad/debug.
        if (cloudOpinionSignal != ai.actuator_signal) {
          DBG_PRINT("[DIVERGENCIA] edge=%d cloud=%d (edge manda, como debe ser)\n",
                    ai.actuator_signal, cloudOpinionSignal);
        }
      }
    }

    // === 4) Render del LCD ===
    lcdRenderLive(moi, t, h);
  }

  if (now - lastHeartbeat >= HEARTBEAT_MS) {
    lastHeartbeat = now;
    if (backendAvailable()) postHeartbeat();
  }
}
