#ifndef HARDWARE_PINS_H
#define HARDWARE_PINS_H

// ============================================================================
// UNCONFIRMED HARDWARE PIN PLACEHOLDERS
// Do NOT set HARDWARE_PINS_CONFIRMED to 1 until you have physically inspected
// your L298N, ultrasonic sensor, GY-906 breakout, motor stall current, and
// battery specifications.
// ============================================================================
#define HARDWARE_PINS_CONFIRMED 0

// Keep MOTORS_ENABLED at 0 during sensor-only tests (Test C).
// Set to 1 ONLY for controlled motor-driver tests (Test D onward).
#define MOTORS_ENABLED 0

// Fixed forward-facing ultrasonic sensor pins (NO servo rotation)
static const int PIN_ULTRASONIC_TRIG = -1;  // PLACEHOLDER - CONFIRM BEFORE WIRING
static const int PIN_ULTRASONIC_ECHO = -1;  // PLACEHOLDER - CONFIRM BEFORE WIRING

// L298N Motor Driver Channel A (Left-side DC motors)
static const int PIN_L298N_ENA = -1;        // PLACEHOLDER PWM pin - CONFIRM BEFORE WIRING
static const int PIN_L298N_IN1 = -1;        // PLACEHOLDER digital pin - CONFIRM BEFORE WIRING
static const int PIN_L298N_IN2 = -1;        // PLACEHOLDER digital pin - CONFIRM BEFORE WIRING

// L298N Motor Driver Channel B (Right-side DC motors)
static const int PIN_L298N_ENB = -1;        // PLACEHOLDER PWM pin - CONFIRM BEFORE WIRING
static const int PIN_L298N_IN3 = -1;        // PLACEHOLDER digital pin - CONFIRM BEFORE WIRING
static const int PIN_L298N_IN4 = -1;        // PLACEHOLDER digital pin - CONFIRM BEFORE WIRING

// GY-906 (MLX90614) uses Arduino Mega hardware I2C (SDA/SCL).
// Confirm module supply voltage (3.3V vs 5V regulator) and pull-up resistors before wiring.
static const uint8_t GY906_I2C_ADDR = 0x5A;

#endif  // HARDWARE_PINS_H
