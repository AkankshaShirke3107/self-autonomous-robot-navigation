/*
 * Stage 5 Arduino Mega Firmware - Mine Inspection Robot
 *
 * Responsibilities:
 * - Acquire fixed forward-facing ultrasonic distance (no servo scanning)
 * - Acquire GY-906 (MLX90614) ambient & object temperatures over I2C
 * - Control 4 DC motors (2 left, 2 right) via L298N (STOP, FORWARD, LEFT, RIGHT)
 * - Enforce independent low-level safety (startup stop, watchdog timeout,
 *   invalid/close-obstacle stop, checksum & command allowlist validation)
 */

#include <Arduino.h>
#include <Wire.h>
#include "hardware_pins.h"

// Serial protocol & timing constants
static const long SERIAL_BAUD_RATE = 115200;
static const unsigned long SENSOR_PUBLISH_INTERVAL_MS = 100;   // 10 Hz
static const unsigned long COMMAND_WATCHDOG_MS = 500;          // Auto-stop if silent
static const unsigned long ULTRASONIC_TIMEOUT_US = 25000;      // ~430 cm max echo
static const float EMERGENCY_STOP_DIST_CM = 20.0;
static const int MAX_SAFE_PWM = 160;

static char rxBuffer[96];
static size_t rxIndex = 0;

static unsigned long txSequence = 0;
static unsigned long lastSensorPublishMs = 0;
static unsigned long lastValidCommandMs = 0;

static bool estopLatched = false;
static String currentAction = "STOP";
static int currentPwm = 0;
static String statusCode = "INIT";

// ---------------------------------------------------------------------------
// Checksum & serial formatting helpers
// ---------------------------------------------------------------------------
uint8_t computeXorChecksum(const char* payload) {
  uint8_t cs = 0;
  for (size_t i = 0; payload[i] != '\0'; ++i) {
    cs ^= static_cast<uint8_t>(payload[i]);
  }
  return cs;
}

bool verifyAndStripChecksum(char* line, char*& payloadOut) {
  char* star = strrchr(line, '*');
  if (star == nullptr || strlen(star + 1) != 2) {
    return false;
  }
  *star = '\0';
  unsigned int provided = 0;
  if (sscanf(star + 1, "%2x", &provided) != 1) {
    return false;
  }
  uint8_t expected = computeXorChecksum(line);
  if (expected != static_cast<uint8_t>(provided)) {
    return false;
  }
  payloadOut = line;
  return true;
}

// ---------------------------------------------------------------------------
// Motor safety & L298N actuation (NO automatic reverse)
// ---------------------------------------------------------------------------
void stopMotors() {
  currentAction = "STOP";
  currentPwm = 0;
#if HARDWARE_PINS_CONFIRMED
  digitalWrite(PIN_L298N_IN1, LOW);
  digitalWrite(PIN_L298N_IN2, LOW);
  digitalWrite(PIN_L298N_IN3, LOW);
  digitalWrite(PIN_L298N_IN4, LOW);
  analogWrite(PIN_L298N_ENA, 0);
  analogWrite(PIN_L298N_ENB, 0);
#endif
}

void applySafeMotorCommand(const String& action, int pwm) {
  int safePwm = constrain(pwm, 0, MAX_SAFE_PWM);

#if !HARDWARE_PINS_CONFIRMED || !MOTORS_ENABLED
  (void)action;
  (void)safePwm;
  stopMotors();
  return;
#else
  if (action == "STOP" || action == "ESTOP" || estopLatched) {
    stopMotors();
    return;
  }

  currentAction = action;
  currentPwm = safePwm;

  if (action == "FORWARD") {
    digitalWrite(PIN_L298N_IN1, HIGH);
    digitalWrite(PIN_L298N_IN2, LOW);
    digitalWrite(PIN_L298N_IN3, HIGH);
    digitalWrite(PIN_L298N_IN4, LOW);
    analogWrite(PIN_L298N_ENA, safePwm);
    analogWrite(PIN_L298N_ENB, safePwm);
  } else if (action == "LEFT") {
    digitalWrite(PIN_L298N_IN1, LOW);
    digitalWrite(PIN_L298N_IN2, HIGH);
    digitalWrite(PIN_L298N_IN3, HIGH);
    digitalWrite(PIN_L298N_IN4, LOW);
    analogWrite(PIN_L298N_ENA, safePwm);
    analogWrite(PIN_L298N_ENB, safePwm);
  } else if (action == "RIGHT") {
    digitalWrite(PIN_L298N_IN1, HIGH);
    digitalWrite(PIN_L298N_IN2, LOW);
    digitalWrite(PIN_L298N_IN3, LOW);
    digitalWrite(PIN_L298N_IN4, HIGH);
    analogWrite(PIN_L298N_ENA, safePwm);
    analogWrite(PIN_L298N_ENB, safePwm);
  } else {
    // Reject any unknown or backward command safely
    stopMotors();
    statusCode = "BAD_CMD";
  }
#endif
}

// ---------------------------------------------------------------------------
// Sensor acquisition: fixed forward ultrasonic + GY-906 (MLX90614)
// ---------------------------------------------------------------------------
bool readForwardUltrasonicCm(float& distanceCmOut) {
#if !HARDWARE_PINS_CONFIRMED
  distanceCmOut = -1.0;
  return false;
#else
  if (PIN_ULTRASONIC_TRIG < 0 || PIN_ULTRASONIC_ECHO < 0) {
    distanceCmOut = -1.0;
    return false;
  }
  digitalWrite(PIN_ULTRASONIC_TRIG, LOW);
  delayMicroseconds(2);
  digitalWrite(PIN_ULTRASONIC_TRIG, HIGH);
  delayMicroseconds(10);
  digitalWrite(PIN_ULTRASONIC_TRIG, LOW);

  unsigned long durationUs = pulseIn(PIN_ULTRASONIC_ECHO, HIGH, ULTRASONIC_TIMEOUT_US);
  if (durationUs == 0) {
    distanceCmOut = -1.0;
    return false;
  }

  float dist = (static_cast<float>(durationUs) * 0.0343f) * 0.5f;
  if (dist < 2.0f || dist > 400.0f) {
    distanceCmOut = -1.0;
    return false;
  }
  distanceCmOut = dist;
  return true;
#endif
}

bool readMlx90614RegisterC(uint8_t regAddr, float& tempCOut) {
  Wire.beginTransmission(GY906_I2C_ADDR);
  Wire.write(regAddr);
  if (Wire.endTransmission(false) != 0) {
    return false;
  }
  uint8_t count = Wire.requestFrom(GY906_I2C_ADDR, static_cast<uint8_t>(3));
  if (count < 3) {
    return false;
  }
  uint16_t lowByte = Wire.read();
  uint16_t highByte = Wire.read();
  (void)Wire.read();  // PEC byte

  uint16_t raw = (highByte << 8) | lowByte;
  if (raw == 0xFFFF || (raw & 0x8000) != 0) {
    return false;
  }
  tempCOut = (static_cast<float>(raw) * 0.02f) - 273.15f;
  return true;
}

bool readGy906Temperatures(float& ambientCOut, float& objectCOut) {
#if !HARDWARE_PINS_CONFIRMED
  ambientCOut = -999.0f;
  objectCOut = -999.0f;
  return false;
#else
  float amb = 0.0f;
  float obj = 0.0f;
  if (!readMlx90614RegisterC(0x06, amb) || !readMlx90614RegisterC(0x07, obj)) {
    ambientCOut = -999.0f;
    objectCOut = -999.0f;
    return false;
  }
  if (amb < -40.0f || amb > 125.0f || obj < -70.0f || obj > 380.0f) {
    ambientCOut = -999.0f;
    objectCOut = -999.0f;
    return false;
  }
  ambientCOut = amb;
  objectCOut = obj;
  return true;
#endif
}

// ---------------------------------------------------------------------------
// Command parser & telemetry publisher
// ---------------------------------------------------------------------------
void handleCommandLine(char* rawLine, bool usValid, float distCm) {
  char* payload = nullptr;
  if (!verifyAndStripChecksum(rawLine, payload)) {
    stopMotors();
    statusCode = "BAD_CS";
    return;
  }

  // Expected: CMD,<seq>,<action>,<pwm>
  char* header = strtok(payload, ",");
  char* seqTok = strtok(nullptr, ",");
  char* actTok = strtok(nullptr, ",");
  char* pwmTok = strtok(nullptr, ",");
  char* extra = strtok(nullptr, ",");

  if (!header || !seqTok || !actTok || !pwmTok || extra != nullptr || strcmp(header, "CMD") != 0) {
    stopMotors();
    statusCode = "BAD_FMT";
    return;
  }

  int pwm = atoi(pwmTok);
  if (pwm < 0 || pwm > 255) {
    stopMotors();
    statusCode = "BAD_PWM";
    return;
  }

  String action = String(actTok);
  action.trim();
  action.toUpperCase();

  lastValidCommandMs = millis();

  if (action == "ESTOP") {
    estopLatched = true;
    stopMotors();
    statusCode = "ESTOP_LATCHED";
    return;
  }

  if (action == "STOP") {
    estopLatched = false;
    stopMotors();
    statusCode = "OK";
    return;
  }

  if (action == "PING") {
    statusCode = estopLatched ? "ESTOP_LATCHED" : "OK";
    return;
  }

  if (estopLatched) {
    stopMotors();
    statusCode = "ESTOP_LATCHED";
    return;
  }

  if (action == "FORWARD" || action == "LEFT" || action == "RIGHT") {
    if (!usValid || distCm < EMERGENCY_STOP_DIST_CM) {
      stopMotors();
      statusCode = usValid ? "ESTOP_OBSTACLE" : "US_INVALID";
      return;
    }
    applySafeMotorCommand(action, pwm);
    statusCode = MOTORS_ENABLED && HARDWARE_PINS_CONFIRMED ? "OK" : "MOTORS_DISABLED";
    return;
  }

  // Reject any unallowlisted command (including BACKWARD)
  stopMotors();
  statusCode = "UNSUPPORTED_CMD";
}

void publishSensorPacket(float distCm, bool usValid, float ambC, float objC, bool thValid) {
  char payload[96];
  char distStr[12];
  char ambStr[12];
  char objStr[12];

  dtostrf(distCm, 1, 2, distStr);
  dtostrf(ambC, 1, 2, ambStr);
  dtostrf(objC, 1, 2, objStr);

  snprintf(
      payload,
      sizeof(payload),
      "SENS,%lu,%lu,%s,%d,%s,%s,%d,%d,%s",
      txSequence++,
      millis(),
      distStr,
      usValid ? 1 : 0,
      ambStr,
      objStr,
      thValid ? 1 : 0,
      estopLatched ? 1 : 0,
      statusCode.c_str());

  uint8_t cs = computeXorChecksum(payload);
  Serial.print(payload);
  Serial.print('*');
  if (cs < 16) {
    Serial.print('0');
  }
  Serial.println(cs, HEX);
}

void setup() {
  stopMotors();  // Motors must remain stopped on startup/reset

#if HARDWARE_PINS_CONFIRMED
  pinMode(PIN_ULTRASONIC_TRIG, OUTPUT);
  pinMode(PIN_ULTRASONIC_ECHO, INPUT);
  pinMode(PIN_L298N_ENA, OUTPUT);
  pinMode(PIN_L298N_IN1, OUTPUT);
  pinMode(PIN_L298N_IN2, OUTPUT);
  pinMode(PIN_L298N_ENB, OUTPUT);
  pinMode(PIN_L298N_IN3, OUTPUT);
  pinMode(PIN_L298N_IN4, OUTPUT);
  stopMotors();
#endif

  Wire.begin();
  Serial.begin(SERIAL_BAUD_RATE);
  lastValidCommandMs = millis();
  statusCode = HARDWARE_PINS_CONFIRMED ? "READY" : "PINS_UNCONFIRMED";
}

void loop() {
  float distCm = -1.0f;
  bool usValid = readForwardUltrasonicCm(distCm);

  float ambC = -999.0f;
  float objC = -999.0f;
  bool thValid = readGy906Temperatures(ambC, objC);

  // Low-level independent safety: stop immediately if obstacle too close or ultrasonic invalid
  if (currentAction != "STOP" && (!usValid || distCm < EMERGENCY_STOP_DIST_CM)) {
    stopMotors();
    statusCode = usValid ? "ESTOP_OBSTACLE" : "US_INVALID";
  }

  // Low-level communication watchdog: stop motors if laptop goes silent
  if (currentAction != "STOP" && (millis() - lastValidCommandMs > COMMAND_WATCHDOG_MS)) {
    stopMotors();
    statusCode = "CMD_TIMEOUT";
  }

  // Read incoming newline-terminated serial commands
  while (Serial.available() > 0) {
    char c = static_cast<char>(Serial.read());
    if (c == '\r') {
      continue;
    }
    if (c == '\n') {
      rxBuffer[rxIndex] = '\0';
      if (rxIndex > 0) {
        handleCommandLine(rxBuffer, usValid, distCm);
      }
      rxIndex = 0;
    } else if (rxIndex < sizeof(rxBuffer) - 1) {
      rxBuffer[rxIndex++] = c;
    } else {
      // Buffer overflow protection
      rxIndex = 0;
      stopMotors();
      statusCode = "RX_OVERFLOW";
    }
  }

  unsigned long nowMs = millis();
  if (nowMs - lastSensorPublishMs >= SENSOR_PUBLISH_INTERVAL_MS) {
    lastSensorPublishMs = nowMs;
    publishSensorPacket(distCm, usValid, ambC, objC, thValid);
  }
}
