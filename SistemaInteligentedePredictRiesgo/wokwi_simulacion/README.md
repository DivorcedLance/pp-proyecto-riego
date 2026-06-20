# Wokwi — Sistema Inteligente de Riego (Edge AI / ESP32)

Simulacion en **Wokwi** del nodo IoT del proyecto. Reproduce la capa
**Edge AI** descrita en `diagnostico.md` (seccion **CRITICO 3**) y
`diagrama_flujo_sistema.tex` (Fase 1 + Fase 4), enviando lecturas
**SEN0193 + DHT22** al backend Flask y activando la electrovalvula
segun la senal de actuacion que devuelve el modelo Gradient Boosting
+ motor Mamdani.

## Hardware virtualizado

| Componente              | Parte Wokwi               | PIN ESP32 | Rol                                                |
|-------------------------|---------------------------|-----------|----------------------------------------------------|
| ESP32 DevKit C v4       | `board-esp32-devkit-c-v4` | —         | Microcontrolador coordinador (nodo)                |
| DHT22                   | `wokwi-dht22`             | GPIO 4    | Temperatura y humedad relativa                     |
| Potenciometro           | `wokwi-potentiometer`     | GPIO 34   | Emula SEN0193 v1.2 (MOI 0-100% capacidad campo)   |
| Modulo rele 1 canal     | `wokwi-relay-module`      | GPIO 26   | Conmuta electrovalvula solenoide 12V/24V           |
| LED azul + R 330 ohm    | `wokwi-led` + resistor    | —         | Emula la electrovalvula solenoide (carga del rele) |
| Buzzer                  | `wokwi-buzzer`            | GPIO 25   | Tono breve al iniciar riego                        |
| LCD 20x4 paralelo       | `wokwi-lcd2004`           | RS=16, E=17, D4=18, D5=19, D6=21, D7=22 | Telemetria local (MOI, T, H, prediccion, rele) |

> La SEN0193 v1.2 fisica mide potencial matrico del suelo (-20 a -30 kPa
> en el rango optimo del arandano). En Wokwi un **potenciometro** la emula
> como porcentaje 0-100% de humedad, que es el formato que espera el
> endpoint Flask (`/api/iot/sensor-data`, campo `moi`).

## Flujo firmware

```
   DHT22 ──┐
           ├──► ESP32 ──HTTP POST──► Flask /api/iot/sensor-data
  Pot(MOI)─┘       │                          │
                   │                          ▼
                   │                ┌─────────────────────┐
                   │                │  Gradient Boosting  │
                   │                │  + Motor Mamdani    │
                   │                └──────────┬──────────┘
                   │                           │ actuator_signal (0|1)
                   │   HTTP GET ◄──────────────┘
                   │   /api/iot/actuator-signal
                   ▼
            ┌──────────────────────┐
            │ Rele (GPIO 26)       │ ──► electrovalvula (LED azul)
            │   + Buzzer (GPIO 25) │     + tono breve al regar
            └──────────────────────┘
```

Periodos configurables (`sketch.ino`):

- `SENSOR_PERIOD_MS = 5000` — envio de lectura al backend.
- Polling de senal cada `2000 ms`.
- `HEARTBEAT_MS = 30000` — POST a `/api/iot/heartbeat`.

## Como abrir el proyecto

1. Ve a <https://wokwi.com/new/esp32> y **borra** el contenido por defecto.
2. Click en el icono `+` > **Load from repository** (o arrastra los 3 archivos
   `sketch.ino`, `diagram.json`, `wokwi.toml` a la carpeta del proyecto).
   Wokwi detecta automaticamente `diagram.json` y `wokwi.toml`.
3. Librerias requeridas (todas se pueden instalar desde `+` > Library
   Manager):
   - **DHT sensor library for ESPx** (beegee-tokyo) — provee `DHTesp.h`.
   - **LiquidCrystal** — viene preinstalada en Wokwi (no requiere accion).
   - **ArduinoJson** — viene preinstalada.
   - **HttpClient** y **WiFi** — vienen preinstaladas.

   > El LCD `wokwi-lcd2004` de Wokwi es **paralelo (HD44780)**, no I2C.
   > Se conecta con 6 cables de datos (RS, E, D4-D7). No instales
   > `LiquidCrystal_I2C` — no aplica para esta parte.

## Conexion al backend Flask (no es localhost)

Wokwi corre la simulacion en la nube, por lo que `http://localhost:5000`
**no es accesible** desde el ESP32 simulado. Hay dos opciones:

### Opcion A — tunel ngrok (recomendado para demos)

En tu PC, con el backend Flask corriendo (`python app.py`):

```bash
ngrok http 5000
```

ngrok te entregara una URL HTTPS del tipo
`https://a1b2c3d4.ngrok-free.app`. Copiala y pegala en `sketch.ino`:

```cpp
const char* API_BASE = "https://a1b2c3d4.ngrok-free.app";
```

> **Importante**: en `app.py` el servidor debe escuchar en
> `0.0.0.0` (ya lo hace: `app.run(debug=True, host='0.0.0.0', port=5000)`).

### Opcion B — servidor publico (VPS / Render / Railway)

Despliega `app.py` (Gunicorn ya esta en `requirements.txt`) en cualquier
plataforma y usa la URL publica en `API_BASE`.

## Que verificar en el backend

Mientras la simulacion corre, en la terminal Flask deberias ver logs
como:

```
POST /api/iot/sensor-data
  -> prediction=1  text="Requiere Riego"  actuator_signal=1
     confidence=0.9987  score_mamdani=62.4
GET  /api/iot/actuator-signal
POST /api/iot/heartbeat
```

Y en el dashboard `http://localhost:5000/dashboard` o
`http://localhost:5000/analisis-vivo` (con monitoreo activo) veras las
lecturas llegar en tiempo real y la prediccion ML + Mamdani en el
historial.

## Como usar la simulacion

1. Ajusta el **potenciometro** (gira la perilla en Wokwi):
   - 0-30%  -> suelo muy seco  -> rele se activa (riego urgente)
   - 30-60% -> suelo seco/optimo bajo -> rele se activa segun T y ETc
   - 60-80% -> optimo arandano -> rele apagado la mayoria del tiempo
   - 80-100%-> saturado       -> rele apagado (riesgo asfixia radicular)
2. La **temperatura** y **humedad** del DHT22 se pueden editar haciendo
   click en el sensor (icono de llave inglesa) en la simulacion.
3. El **LCD 20x4** muestra en vivo: MOI, T, H, prediccion del modelo y
   estado del rele.
4. El **LED azul** (conectado al contacto NO del rele) se enciende
   cuando el backend envia `actuator_signal=1` — representa la
   electrovalvula solenoide conmutada. El **buzzer** emite ademas un
   pulso breve de 120 ms.

## Limitaciones conocidas

- Wokwi no simula latencia real de red WiFi ni ESP-NOW; las llamadas
  HTTP son casi instantaneas. Para reproducir la latencia del
  paper se recomienda agregar `delay()` simulados o usar la opcion
  **Network Throttling** del navegador.
- El DHT22 simulado puede forzarse desde el panel del componente, pero
  no reacciona a perturbaciones del potenciometro de MOI (escenarios
  cruzados hay que configurarlos manualmente).
- `firebaseio.com` y `generativelanguage.googleapis.com` (Gemini) no son
  accesibles desde Wokwi; en la simulacion esos modulos se omiten y
  el endpoint IoT responde con la rama `ml` + `se` (Mamdani).
