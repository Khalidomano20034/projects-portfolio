// =====================================================================
//  LINE FOLLOWER — 8 sensors, PID, 90° corners + curves + intersections
//  Your wiring and your motor directions. Digital sensors (black = 1).
// =====================================================================

// ── EDIT HERE ONLY ───────────────────────────────────────────────────
int   MAX_SPEED    = 180;   // straights. Raise by 20 per clean lap, up to 255
int   MIN_SPEED    = 12;   // curves never slower than this
float SLOW         = 8;     // slow-down in curves (per unit of error)
float Kp           = 16;    // steering strength
float Ki           = 0.04;  // removes a steady drift to one side (keep small)
float Kd           = 38;    // anti-wobble: brakes the turn before it overshoots
int   SEARCH_SPEED = 145;   // lowered from 180 so it doesn't overshoot the centre sensors when spinning
// ─────────────────────────────────────────────────────────────────────

// Motor pins
#define IN1 8
#define IN2 7
#define ENA 9
#define IN3 6
#define IN4 5
#define ENB 10

// Sensor pins: left to right
const int NS = 8;
int sensors[NS] = {2, 3, 4, 11, 12, A2, A1, A0};
int weights[NS] = {-7, -5, -3, -1, 1, 3, 5, 7};

const unsigned long LOOP_US       = 4000; // control loop every 4 ms
const int           DWIN          = 5;    // D = change of error over 5 loops (20 ms)
const float         I_LIMIT       = 100;  // anti-windup limit for the I sum
const unsigned long CORNER_MEMORY = 600;  // ms: trust the corner side this long
const unsigned long CORNER_BRAKE  = 150;  // ms: slow down when a corner appears
const unsigned long MAX_SEARCH_MS = 700;  // ms: stop if spinning longer than this
const unsigned long DEAD_END_MS   = 120;  // ms: all-white when centered = end of line

// state
float lastError = 0, eAbsF = 0, iSum = 0;
float hist[DWIN];
int   hi = 0;
int   cornerDir = 0;            // -1 = 90° corner to the left, +1 = right
unsigned long cornerAt = 0;
bool  searching = false;        // spinning until the line is under the CENTRE
int   searchDir = 0;
bool  running = false;
unsigned long onLineSince = 0, allBlackSince = 0, lostSince = 0, searchStart = 0, t0 = 0;

void stopMotors() {
  analogWrite(ENA, 0);
  analogWrite(ENB, 0);
}

// speeds -255..255, negative = backwards (your motor directions)
void setMotors(int rightSpeed, int leftSpeed) {
  rightSpeed = constrain(rightSpeed, -255, 255);
  leftSpeed  = constrain(leftSpeed,  -255, 255);

  if (rightSpeed >= 0) { digitalWrite(IN1, HIGH); digitalWrite(IN2, LOW); }
  else                 { digitalWrite(IN1, LOW);  digitalWrite(IN2, HIGH); }

  if (leftSpeed >= 0)  { digitalWrite(IN3, LOW);  digitalWrite(IN4, HIGH); }
  else                 { digitalWrite(IN3, HIGH); digitalWrite(IN4, LOW); }

  analogWrite(ENA, abs(rightSpeed));
  analogWrite(ENB, abs(leftSpeed));
}

// spin in place: +1 = right, -1 = left
void spin(int dir) {
  if (dir > 0) setMotors(-SEARCH_SPEED, SEARCH_SPEED);
  else         setMotors(SEARCH_SPEED, -SEARCH_SPEED);
}

void resetControl() {
  lastError = 0; eAbsF = 0; iSum = 0; hi = 0;
  for (int i = 0; i < DWIN; i++) hist[i] = 0;
  cornerDir = 0; searching = false;
  lostSince = 0; searchStart = 0;
}

void setup() {
  for (int i = 0; i < NS; i++) pinMode(sensors[i], INPUT);
  pinMode(IN1, OUTPUT); pinMode(IN2, OUTPUT); pinMode(ENA, OUTPUT);
  pinMode(IN3, OUTPUT); pinMode(IN4, OUTPUT); pinMode(ENB, OUTPUT);
  pinMode(LED_BUILTIN, OUTPUT);
  stopMotors();
  resetControl();
}

void loop() {
  if (micros() - t0 < LOOP_US) return;   // fixed 4 ms rhythm
  t0 = micros();

  // ---- read sensors ----
  int v[NS], total = 0, weightedSum = 0;
  for (int i = 0; i < NS; i++) {
    v[i] = digitalRead(sensors[i]);
    total += v[i];
    weightedSum += v[i] * weights[i];
  }
  int  leftBlack  = v[0] + v[1] + v[2] + v[3];
  int  rightBlack = v[4] + v[5] + v[6] + v[7];
  bool centre     = v[3] || v[4];

  // ---- WAITING: start after sitting on the line for 1 s ----
  if (!running) {
    stopMotors();
    bool onLine = (total >= 1 && total <= 4);
    if (!onLine) { onLineSince = 0; digitalWrite(LED_BUILTIN, LOW); return; }
    if (onLineSince == 0) onLineSince = millis();
    digitalWrite(LED_BUILTIN, HIGH);               // LED on = line seen
    if (millis() - onLineSince > 1000) {           // GO
      running = true; allBlackSince = 0;
      resetControl();
      digitalWrite(LED_BUILTIN, LOW);
    }
    return;
  }

  // ---- LIFTED: all 8 black for 0.3 s -> stop and wait again ----
  if (total == NS) {
    if (allBlackSince == 0) allBlackSince = millis();
    if (millis() - allBlackSince > 300) { stopMotors(); running = false; onLineSince = 0; return; }
    setMotors(MIN_SPEED, MIN_SPEED);               // short black patch: straight on
    return;
  }
  allBlackSince = 0;

  // ---- SEARCHING: keep spinning until the line is under the centre ----
  if (searching) {
    if (centre) {                                  // found it: follow again, clean start
      searching = false; cornerDir = 0; iSum = 0;
      for (int i = 0; i < DWIN; i++) hist[i] = 0;
    } else if (millis() - searchStart > MAX_SEARCH_MS) {
      // Timed out (off the track): stop completely
      stopMotors();
      running = false;
      searching = false;
      onLineSince = 0;
      return;
    } else {
      spin(searchDir);
      return;
    }
  }

  // ---- INTERSECTION vs 90° CORNER ----
  if (total >= 5) {
    // X-intersection or crossing: lock straight so it doesn't get trapped in the loop
    cornerDir = 0;
    lostSince = 0;
    setMotors(MAX_SPEED, MAX_SPEED);
    return;
  } else if (leftBlack >= 3 && rightBlack == 0) {
    cornerDir = -1; cornerAt = millis();
  } else if (rightBlack >= 3 && leftBlack == 0) {
    cornerDir =  1; cornerAt = millis();
  }
  bool cornerFresh = (cornerDir != 0 && millis() - cornerAt < CORNER_MEMORY);

  // ---- LOST or DEAD END (total == 0) ----
  if (total == 0) {
    // 1. If we just saw a 90° corner or the line slid off the outer edge -> spin to find it
    if (cornerFresh || abs(lastError) >= 3.0) {
      searchDir = cornerFresh ? cornerDir : (lastError > 0 ? 1 : -1);
      searching = true;
      searchStart = millis();
      lostSince = 0;
      iSum = 0;
      spin(searchDir);
      return;
    }
    // 2. Otherwise the line was centered and suddenly ended -> Dead End / Finish Line!
    if (lostSince == 0) lostSince = millis();
    if (millis() - lostSince > DEAD_END_MS) {
      stopMotors();
      running = false;
      onLineSince = 0;
      return;
    }
    setMotors(MIN_SPEED, MIN_SPEED); // coast straight briefly across tiny tape gaps
    return;
  }
  lostSince = 0;

  // ---- PID ----
  float error = (float)weightedSum / total;        // -7 line far left … +7 far right
  lastError = error;

  float old = hist[hi];                            // error 20 ms ago
  hist[hi] = error;
  hi = (hi + 1) % DWIN;
  float d = error - old;

  iSum += error;                                   // I with anti-windup
  iSum = constrain(iSum, -I_LIMIT, I_LIMIT);

  // ---- speed: fast on straights, slower in curves, brake at corners ----
  eAbsF += (abs(error) - eAbsF) * 0.25;
  float base = MAX_SPEED - SLOW * eAbsF;
  if (base < MIN_SPEED) base = MIN_SPEED;
  if (cornerFresh && millis() - cornerAt < CORNER_BRAKE) base = MIN_SPEED;

  float correction = Kp * error + Ki * iSum + Kd * d;
  float leftSpeed  = base + correction;
  float rightSpeed = base - correction;

  float over = max(leftSpeed, rightSpeed) - 255;   // at full speed: shift both down
  if (over > 0) { leftSpeed -= over; rightSpeed -= over; }   // so the turn isn't lost

  setMotors((int)rightSpeed, (int)leftSpeed);
}