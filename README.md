# Self-Autonomous Navigation Using Reinforcement Learning and Computer Vision

A modular, software-first autonomous mobile robot project designed to navigate dark, obstacle-filled environments using computer vision, ultrasonic + thermal sensing, rule-based navigation, and Reinforcement Learning (PPO).

## Confirmed Hardware
- **Controller:** Arduino Mega (USB Serial to laptop)
- **Distance Sensor:** 1x Ultrasonic sensor mounted on 1x SG90 micro servo motor
- **Thermal Sensor:** 1x GY-906 (MLX90614)
- **Vision:** External USB webcam (connected to laptop)
- **Illumination:** External torch (illumination only, not an input sensor)
- **Actuation:** L298N motor driver + 4x DC motors (rated 3–6 V)
- **Compute:** Laptop placed beside the robot

## Project Structure
```text
Final Year Project/
├── arduino/                  # Arduino Mega sketches (added in hardware stages)
├── python/                   # Laptop-side Python software
│   ├── config/               # Configuration and constants
│   ├── hardware/             # Serial bridge & camera interfaces
│   ├── perception/           # OpenCV & sensor fusion
│   ├── simulation/           # Simulated sensors & robot environment
│   ├── navigation/           # Rule-based & RL navigation controllers
│   ├── rl/                   # Gymnasium environment, PPO training & evaluation
│   └── tests/                # Standalone verification scripts
├── models/                   # Saved trained RL models
├── logs/                     # Training & telemetry logs
├── requirements.txt          # Python dependencies
└── .gitignore                # Git ignore rules
```

## Stage 1: Environment Setup

### 1. Activate the Virtual Environment (PowerShell)
```powershell
.\venv\Scripts\Activate.ps1
```

### 2. Install Dependencies
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Verify Installation
```powershell
python -c "import cv2, numpy, serial, torch, gymnasium, stable_baselines3; print('All imports OK!'); print('PyTorch CUDA available:', torch.cuda.is_available())"
```
