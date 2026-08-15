#include <Servo.h>

const uint8_t SERVO_PINS[3] = {3, 5, 6};
const uint8_t MOTOR_PINS[3] = {9, 10, 11};
const uint8_t FSR_PINS[3] = {A0, A1, A2};
const int PWM_MIN_US = 500;
const int PWM_MAX_US = 2500;
const int FSR_DEADBAND = 40;
const float SMOOTH = 0.35f;

Servo fingers[3];
float current_us[3] = {PWM_MIN_US, PWM_MIN_US, PWM_MIN_US};
float target_us[3] = {PWM_MIN_US, PWM_MIN_US, PWM_MIN_US};
char line[48];
uint8_t len = 0;

void applyTargets(const int *values) {
  for (uint8_t i = 0; i < 3; i++) {
    target_us[i] = constrain(values[i], PWM_MIN_US, PWM_MAX_US);
  }
}

void parseLine() {
  int values[3] = {0, 0, 0};
  uint8_t idx = 0;
  char *tok = strtok(line, ",");
  while (tok != NULL && idx < 3) {
    values[idx++] = atoi(tok);
    tok = strtok(NULL, ",");
  }
  if (idx == 3) {
    applyTargets(values);
  }
}

void readSerial() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\n') {
      line[len] = '\0';
      parseLine();
      len = 0;
    } else if (len < sizeof(line) - 1) {
      line[len++] = c;
    }
  }
}

void updateServos() {
  for (uint8_t i = 0; i < 3; i++) {
    current_us[i] += SMOOTH * (target_us[i] - current_us[i]);
    fingers[i].writeMicroseconds((int)current_us[i]);
  }
}

void updateHaptics() {
  for (uint8_t i = 0; i < 3; i++) {
    int raw = analogRead(FSR_PINS[i]);
    int duty = 0;
    if (raw > FSR_DEADBAND) {
      duty = map(raw, FSR_DEADBAND, 1023, 60, 255);
    }
    analogWrite(MOTOR_PINS[i], duty);
  }
}

void setup() {
  Serial.begin(115200);
  for (uint8_t i = 0; i < 3; i++) {
    fingers[i].attach(SERVO_PINS[i], PWM_MIN_US, PWM_MAX_US);
    fingers[i].writeMicroseconds(PWM_MIN_US);
    pinMode(MOTOR_PINS[i], OUTPUT);
    analogWrite(MOTOR_PINS[i], 0);
  }
}

void loop() {
  readSerial();
  updateServos();
  updateHaptics();
  delay(10);
}