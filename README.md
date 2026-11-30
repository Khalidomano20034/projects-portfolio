# Khalid Fath Alrahman — Projects & Competitions

Engineering student at the **Islamic University of Madinah (IUM)**.
This repository collects my projects and competitions: the **source code**, a short description and proof (certificate / leaderboard) for each.

## Repository structure
```
projects-portfolio/
├── line-follower-robot/          # Arduino code — 1st place line-follower robot
│   ├── fast_follow/fast_follow.ino   (final competition code: PID + corners + intersections)
│   └── race/race.ino                 (earlier QTR-library PD version)
├── madinah-crowd-forecasting/    # Kaggle solution — Madinah Ethical AI Competition
│   ├── madinah_crowd_forecasting.ipynb
│   └── src/  (madinah_crowd_solution.py, gap2.py, v18_master.py)
└── images/                       # certificates & leaderboard
```

| # | Project | Field | Date | Result |
|---|---------|-------|------|--------|
| 1 | [Line-Follower Robot](#1-line-follower-robot--mechatronics-camp) | Robotics / Embedded | Nov 11, 2026 | 🥇 **1st place** (team) |
| 2 | [ASME IUM CAD Cup](#2-asme-ium-cad-cup) | Mechanical design / CAD | Oct 7–11, 2026 | Participant |
| 3 | [Madinah Ethical AI Competition](#3-madinah-ethical-ai-competition) | Machine learning / Computer vision data | Nov 2026 | Ranked **80 / 456** teams |

---

## 1. Line-Follower Robot — Mechatronics Camp

**Organizer:** Innovation & Entrepreneurship Center, Islamic University of Madinah
**Result:** 🥇 First place with my team — awarded for excellence in building and programming the robot.

With my team I built and programmed an autonomous line-following robot car for the Mechatronics Camp line-follower championship. The robot reads the track with an infrared sensor array and corrects its steering in real time to follow the line as fast as possible. The competition rules did not allow design changes after approval, so the work focused on tuning the control code for speed and stability.

📂 **Code:** [`line-follower-robot/`](line-follower-robot/) — PID line following with 8 sensors, speed scheduling, 90° corner and intersection handling.

**Hardware**
- Arduino Nano (controller)
- L298N dual H-bridge motor driver
- Pololu QTR-8RC 8-channel IR reflectance sensor array
- DC motors, chassis and battery pack

![Line-follower first-place certificate](images/line-follower-1st-place-certificate.png)

---

## 2. ASME IUM CAD Cup

**Organizer:** ASME IUM Student Section, Faculty of Engineering, Islamic University of Madinah
**Dates:** October 7–11, 2026
**Result:** Certificate of participation

A computer-aided design competition run by the ASME student section at IUM, where participants model and present engineering parts and designs in CAD software.

![ASME IUM CAD Cup certificate](images/asme-cad-cup-certificate.jpg)

---

## 3. Madinah Ethical AI Competition

**Platform:** Kaggle (community competition)
**Data:** Real CCTV crowd counts from Madinah
**Result:** Ranked **80th of 456 teams** on the leaderboard

A team machine-learning competition on forecasting crowd counts from real CCTV data in Madinah. The leaderboard was used to qualify teams for an in-person hackathon in Madinah.

📂 **Code:** [`madinah-crowd-forecasting/`](madinah-crowd-forecasting/) — leakage-free forecasting pipeline with LightGBM / XGBoost / CatBoost, prayer-time alignment and camera-gap filling.

![Madinah Ethical AI Competition leaderboard result](images/madinah-ethical-ai-leaderboard.png)
