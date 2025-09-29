# Bosu Balance Sensor

[![Python](https://img.shields.io/badge/python-3.8%2B-blue)](https://www.python.org/)\
[![License:
MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)\
[![Dependencies](https://img.shields.io/badge/dependencies-numpy%2C%20pandas%2C%20scipy%2C%20matplotlib-green)](requirements.txt)

A **wearable balance tracking system** that uses an accelerometer and
gyroscope to measure body movement. Designed to help analyze how much or
how little children move, providing an **understandable measurement** of
balance and activity levels.

------------------------------------------------------------------------

## 📖 Project Overview

-   **Goal**: Record motion data and translate it into clear,
    interpretable balance metrics.\
-   **Hardware**: Wearable sensor (e.g., WT901
    accelerometer/gyroscope).\
-   **Software**: Python application with calibration, filtering,
    feature extraction, and reporting.\
-   **Output**: CSV logs, computed movement indices, and visual reports
    (PDF).

------------------------------------------------------------------------

## ⚙️ Features

✅ Real-time data collection from wearable sensors\
✅ Calibration support for sensor accuracy\
✅ Signal processing (filtering, detrending, trimming)\
✅ Balance feature extraction (sway indices, roll/pitch analysis)\
✅ Automated CSV + PDF report generation\
✅ Tkinter-based GUI for recording and managing trials

------------------------------------------------------------------------

## 📂 Repository Structure

    bosu_final.py    # Main application script

Key Components: - **TrialRecorder** -- manages trial sessions and CSV
logging\
- **Calibrator** -- handles sensor calibration and adjustments\
- **App** -- GUI for interacting with the system

------------------------------------------------------------------------

## 🚀 Getting Started

### Prerequisites

-   Python 3.8+\

-   Install dependencies:

    ``` bash
    pip install numpy pandas scipy matplotlib
    ```

### Running the Application

``` bash
python bosu_final.py
```

The GUI window will open, allowing you to start trials and generate
reports.

------------------------------------------------------------------------

## 📊 Usage Workflow

1.  **Connect the wearable sensor** (default port: `1399`)\
2.  **Calibrate** the sensor inside the app\
3.  **Run trials** -- start/stop recording sessions\
4.  **Analyze results** -- view CSV logs and PDF reports with sway
    indices and visualizations

------------------------------------------------------------------------

## 🖼️ Demo

👉 *Add screenshots or diagrams here* (examples):\
- GUI main window\
- Example PDF report with sway plots\
- Setup diagram of sensor on Bosu ball

------------------------------------------------------------------------

## ✨ Future Improvements

-   Cloud dashboard integration for long-term tracking\
-   Support for multiple sensor types\
-   Mobile-friendly app for parents & coaches

------------------------------------------------------------------------

## 📜 License

This project is licensed under the [MIT License](LICENSE).
