
const uint8_t PIN_LED_TOP = 5;    // above the sample, for the camera
const uint8_t PIN_LED_BOT = 6;    // below the sample, for the spectral read
const uint8_t PIN_MQ3     = A0;
const uint8_t PIN_MQ135   = A3;
const uint8_t PIN_MQ138   = A2;

const bool LED_ACTIVE_HIGH = true;


const uint16_t T_LED_SETTLE   = 120;     // ms, LED output stabilisation
const uint8_t  MQ_SAMPLES     = 16;      // averaged per channel
const uint8_t  MQ_SETTLE_US   = 200;     // ADC mux settling between reads
const uint32_t IDLE_BLACKOUT  = 600000;  // 10 min with no command -> lights off

// ---------------- state ----------------
enum LightMode { L_DARK, L_SPECTRAL, L_CAMERA };
LightMode lightMode = L_DARK;
uint32_t  lastCmdMs = 0;

static void drive(uint8_t pin, bool on) {
  digitalWrite(pin, (on == LED_ACTIVE_HIGH) ? HIGH : LOW);
}

void setLightMode(LightMode m) {
  drive(PIN_LED_TOP, false);        
  drive(PIN_LED_BOT, false);
  delay(5);
  if      (m == L_SPECTRAL) drive(PIN_LED_BOT, true);
  else if (m == L_CAMERA)   drive(PIN_LED_TOP, true);
  lightMode = m;
  delay(T_LED_SETTLE);
}

const char* modeName() {
  switch (lightMode) {
    case L_SPECTRAL: return "SPECTRAL";
    case L_CAMERA:   return "CAMERA";
    default:         return "DARK";
  }
}

uint16_t readMQ(uint8_t pin) {
  analogRead(pin);                      // throwaway: settle the ADC mux
  delayMicroseconds(MQ_SETTLE_US);
  uint32_t sum = 0;
  for (uint8_t i = 0; i < MQ_SAMPLES; i++) {
    sum += analogRead(pin);
    delayMicroseconds(MQ_SETTLE_US);
  }
  return (uint16_t)(sum / MQ_SAMPLES);
}

void emitGas() {
  uint16_t a = readMQ(PIN_MQ3);
  uint16_t b = readMQ(PIN_MQ135);
  uint16_t c = readMQ(PIN_MQ138);
  Serial.print("GAS,");
  Serial.print(a); Serial.print(',');
  Serial.print(b); Serial.print(',');
  Serial.println(c);
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_LED_TOP, OUTPUT);
  pinMode(PIN_LED_BOT, OUTPUT);
  setLightMode(L_DARK);                 // known state at boot
  lastCmdMs = millis();
  Serial.println("RDY");
}

void loop() {
  if (lightMode != L_DARK && (millis() - lastCmdMs) > IDLE_BLACKOUT) {
    setLightMode(L_DARK);               // Pi died mid-sequence; don't cook the LED
  }

  if (!Serial.available()) return;
  char ch = (char)Serial.read();
  if (ch == '\n' || ch == '\r' || ch == ' ') return;
  lastCmdMs = millis();

  switch (ch) {
    case 'D': setLightMode(L_DARK);     Serial.println("OK DARK");     break;
    case 'S': setLightMode(L_SPECTRAL); Serial.println("OK SPECTRAL"); break;
    case 'C': setLightMode(L_CAMERA);   Serial.println("OK CAMERA");   break;
    case 'G': emitGas();                                               break;
    case '?': Serial.print("MODE "); Serial.println(modeName());       break;
    default:  Serial.print("ERR "); Serial.println(ch);                break;
  }
}