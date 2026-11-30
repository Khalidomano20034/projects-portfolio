# Line-Follower Robot — 🥇 1st Place, Mechatronics Camp (IUM, Nov 11, 2026)

Arduino code for our team's line-following robot. It won first place in the line-follower championship of the Mechatronics Camp at the Islamic University of Madinah, run by the Innovation & Entrepreneurship Center.

## Hardware
| Part | Use |
|------|-----|
| Arduino Nano | Main controller |
| L298N dual H-bridge | Drives the two DC motors (PWM on ENA/ENB) |
| 8-channel IR sensor array (QTR-8RC) | Reads the line |
| 2 × DC (TT) motors | Differential drive |

**Pins:** motors IN1=8, IN2=7, ENA=9, IN3=6, IN4=5, ENB=10. Sensors (left → right): 2, 3, 4, 11, 12, A2, A1, A0.

## Code
| Sketch | Description |
|--------|-------------|
| [`fast_follow/fast_follow.ino`](fast_follow/fast_follow.ino) | **Final version** (last edited on competition day). PID control with 8 digital sensors. It handles 90° corners, curves and intersections. |
| [`race/race.ino`](race/race.ino) | Earlier race version. It uses the `QTRSensors` library with calibration and analog readings, and PD control. |

### How `fast_follow.ino` works
- **Fixed 4 ms control loop.** The robot reads the sensors and updates the motors every 4 ms.
- **Line position.** Each of the 8 sensors has a weight (−7 … +7). The weighted average of the sensors that see black gives the error.
- **PID steering.** `Kp = 16`, `Ki = 0.04` (with anti-windup), `Kd = 38`. The D term uses the error change over the last 20 ms, which reduces wobble.
- **Speed scheduling.** The robot runs at full speed on straights and slows down in proportion to a filtered error in curves. If one wheel would go above 255, both wheels are shifted down so the robot never loses the turn.
- **90° corners.** When 3 or more sensors on one side see black, the robot remembers the corner direction for 600 ms and brakes briefly. If the line disappears, it spins toward that side until the line is under the centre sensors again.
- **Intersections.** When 5 or more sensors see black, the robot goes straight through the crossing.
- **Safety and start/stop.**
  - It starts automatically after sitting on the line for 1 s.
  - It stops if it is lifted (all sensors black), at a dead end or finish line, or if it searches for the line for more than 700 ms.

### Tuning
All tuning values are at the top of the sketch, in the `EDIT HERE ONLY` block: `MAX_SPEED`, `MIN_SPEED`, `SLOW`, `Kp`, `Ki`, `Kd` and `SEARCH_SPEED`.

## Upload
1. Open the sketch folder in the Arduino IDE.
2. Select **Board: Arduino Nano**. Choose **ATmega328P (Old Bootloader)** if the upload fails.
3. Upload.

`race.ino` also needs the **QTRSensors** library by Pololu (Library Manager).

![Certificate](../images/line-follower-1st-place-certificate.png)
