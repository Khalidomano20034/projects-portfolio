// =====================================================================
//  RACE CODE — ICM Mechatronics Camp line follower
//  Same robot, same wiring as the camp (wiring sheet). Only the code changes.
//  Arduino Nano + L298N (ENA/ENB jumpers removed) + QTR-8RC + 2 TT motors.
//
//  What makes it faster than step6_pd:
//   1. Runs near full PWM (255) on straights, and slows only when the
//      error grows (speed scheduling) instead of one fixed BASE.
//   2. Saturation-safe steering: when a wheel would pass 255, BOTH wheels
//      shift down, so the turn is never "eaten" by constrain().
//   3. Stronger PD, filtered D, faster loop (4 ms instead of 5 ms).
//   4. Edge extrapolation + hard pivot when the line is lost, so it comes
//      back by itself instead of costing an "exit".
//   5. Waits until it is placed on the line after calibration (no rush).
// =====================================================================
#include <QTRSensors.h>

// ── EDIT HERE ONLY ───────────────────────────────────────────────────
const int   PWM_MIN_L = 70;    // your min_pwm measurement (left wheel)
const int   PWM_MIN_R = 70;    // your min_pwm measurement (right wheel)

const int   MAX_SPEED = 255;   // speed on straights (0..255). Start at 180, raise.
const int   MIN_SPEED = 120;   // never slower than this in a curve
const float SLOW      = 0.05;  // how much to slow per unit of |error| (0 = never)
const float Kp        = 0.16;  // steering on error   (error is -1000..+1000)
const float Kd        = 3.8;   // braking on error change
const int   TURN      = 220;   // pivot power when the line is lost
// ─────────────────────────────────────────────────────────────────────

#define USE_POTS 0   // 1 = potentiometer on A6 sets MAX_SPEED, on A7 sets Kd (for tuning hour)

const int ENA = 9,  IN1 = 8, IN2 = 7;   // left wheel
const int ENB = 10, IN3 = 6, IN4 = 5;   // right wheel
const int LED = 13;
const unsigned long LOOP_US = 4000;     // control loop: every 4 ms
const float D_FILTER = 0.35;            // 0..1, lower = smoother D
const int   LOST_E   = 1300;            // error used while the line is lost

QTRSensors qtr;
const uint8_t N = 8;
uint16_t v[N];                          // 0 white … 1000 black

int maxSpeed = MAX_SPEED;
float kd = Kd;

// ── motors (same as camp: cmd -255..255, dead-band compensated) ──────
void wheel(int en, int a, int b, int pmin, int cmd) {
  cmd = constrain(cmd, -255, 255);
  digitalWrite(a, cmd >= 0 ? HIGH : LOW);
  digitalWrite(b, cmd >= 0 ? LOW : HIGH);
  int m = abs(cmd);
  analogWrite(en, m == 0 ? 0 : map(m, 1, 255, pmin, 255));
}

void drive(int left, int right) {
  wheel(ENA, IN1, IN2, PWM_MIN_L, left);
  wheel(ENB, IN3, IN4, PWM_MIN_R, right);
}

// ── calibration: drag it left/right over the tape while the LED is on ─
void calibrate() {
  qtr.setTypeRC();
  // left → right of the robot, pins to the back: printed 8 … 1. Reversed? flip this line
  qtr.setSensorPins((const uint8_t[]){A2, A1, A0, 12, 11, 4, 3, 2}, N);
  qtr.setTimeout(2000);                 // black reads cap at 2 ms → loop stays at 4 ms
  delay(1000);
  digitalWrite(LED, HIGH);              // 4 s: sweep so every sensor crosses the tape
  unsigned long t = millis();
  while (millis() - t < 4000) qtr.calibrate();
  digitalWrite(LED, LOW);
  bool weak = true;
  while (weak) {                        // a sensor never saw white AND black: fix height
    weak = false;
    for (uint8_t i = 0; i < N; i++)
      if (qtr.calibrationOn.maximum[i] - qtr.calibrationOn.minimum[i] < 500) weak = true;
    if (weak) { digitalWrite(LED, !digitalRead(LED)); delay(100); }
  }
}

// ── error: -1000 (line far left) … 0 (centre) … +1000 (line far right) ─
int lastSide = 0;
bool lost = false;

int readError() {
  qtr.readCalibrated(v);
  long sum = 0, w = 0;
  bool seen = false;
  for (uint8_t i = 0; i < N; i++) {
    if (v[i] > 200) seen = true;
    if (v[i] < 50) continue;            // white: ignore
    sum += v[i];
    w += (long)v[i] * i;
  }
  lost = !seen;
  if (lost) return lastSide * LOST_E;
  int e = (int)(((w * 1000L / sum) - 3500L) * 1000L / 3500L);
  // only the outermost sensor sees the line: it is leaving → push past ±1000
  if (v[0] > 200 && v[1] < 200 && e < -800) e = -1000 - (int)((1000 - v[0]) * 3L / 10);
  if (v[7] > 200 && v[6] < 200 && e >  800) e =  1000 + (int)((1000 - v[7]) * 3L / 10);
  if (abs(e) > 250) lastSide = e > 0 ? 1 : -1;
  return e;
}

// ── wait on the start line: centre sensors must see tape for 0.5 s ────
void waitForStart() {
  unsigned long onSince = 0;
  while (true) {
    readError();
    bool centre = v[3] > 500 || v[4] > 500;
    if (!centre) onSince = 0;
    else if (onSince == 0) onSince = millis();
    else if (millis() - onSince > 500) break;
    digitalWrite(LED, (millis() / 250) % 2);   // blinking = waiting for the line
    delay(5);
  }
  digitalWrite(LED, HIGH);              // solid = going in 1 s, hands off
  delay(1000);
  digitalWrite(LED, LOW);
  lastSide = 0;
}

unsigned long t0;
int ePrev = 0;
float dF = 0, eAbsF = 0;

void setup() {
  pinMode(ENA, OUTPUT); pinMode(IN1, OUTPUT); pinMode(IN2, OUTPUT);
  pinMode(ENB, OUTPUT); pinMode(IN3, OUTPUT); pinMode(IN4, OUTPUT);
  pinMode(LED, OUTPUT);
  drive(0, 0);
  calibrate();
#if USE_POTS
  maxSpeed = map(analogRead(A6), 0, 1023, 100, 255);
  kd = analogRead(A7) * (6.0 / 1023.0);
#endif
  waitForStart();
  ePrev = readError();
  t0 = micros();
}

void loop() {
  if (micros() - t0 < LOOP_US) return;
  t0 += LOOP_US;

  int e = readError();

  if (lost) {                           // line gone: pivot toward where it was
    drive(lastSide * TURN, -lastSide * TURN);
    ePrev = e;
    return;
  }

  int d = e - ePrev;
  ePrev = e;
  dF    += (d - dF) * D_FILTER;                 // filtered D
  eAbsF += (abs(e) - eAbsF) * 0.2;              // smoothed |error| → speed

  float c = Kp * e + kd * dF;
  float base = maxSpeed - SLOW * eAbsF;
  if (base < MIN_SPEED) base = MIN_SPEED;

  float L = base + c, R = base - c;
  float over = max(L, R) - 255;                 // keep the full turn difference
  if (over > 0) { L -= over; R -= over; }

  drive((int)L, (int)R);
}
