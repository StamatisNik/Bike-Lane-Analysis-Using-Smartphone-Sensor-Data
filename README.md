# Assessing Bicycle Lane Quality Using Smartphone Sensor Data

**Course:** 5ARE0 – Data Analytics (Quarter 1, Academic Year 2026–2027)  
**Assignment:** Assessing Bicycle Lane Quality Using Smartphone Sensor Data  
**Submission Package:** `group21_HAR_submission.zip`  
**Group:** Group 21
| Name | Student ID | Email |
| :--- | :--- | :--- |
| Stamatis Nikoloudakis | 2408279 | s.nikoloudakis@student.tue.nl |
| Steve Mathew Jose | 2555875 | s.m.jose@student.tue.nl |
| Yash Umale | 2517043 | y.r.umale@student.tue.nl |

---

## Project Overview

This project implements a data analytics pipeline to assess bicycle lane quality (classifying surfaces as **Smooth** or **Bumpy**) using smartphone inertial sensor data. We're interested in leveraging standard smartphone sensors (Accelerometer, Gyroscope, Gravity) to collect raw time-series data that can train unsupervised and supervised models to map surface anomalies to patterns in the dataset.

---

## Setup Instructions

Follow these steps to set up the environment and run the notebook on your PC:

### 1: Clone Repository or Extract the ZIP
Ensure that the submission archive or repository is extracted to your local system with the following directory layout:
```text
group21_HAR_submission/
├── group21.ipynb
├── README.md
├── requirements.txt
└── data/
   ├── Bumpy_1/ ... Bumpy_12/
   │   ├── Accelerometer.csv
   │   ├── Gyroscope.csv
   │   └── Gravity.csv
   ├── Smooth_1/ ... Smooth_10/
   │   ├── Accelerometer.csv
   │   ├── Gyroscope.csv
   │   └── Gravity.csv
   └── Normal_ride_1/ ... Normal_ride_12/
       ├── Accelerometer.csv
       ├── Gyroscope.csv
       └── Gravity.csv
```

### 2: Create a Virtual Environment
Note: You will need Python 3.12 (or 3.10+) installed to run this step as per expectation:

* **On Windows (CMD):**
  ```cmd
  python -m venv bikevenv
  .\bikevenv\Scripts\activate.bat
  ```

* **On macOS / Linux:**
  ```bash
  python3 -m venv bikevenv
  source bikevenv/bin/activate
  ```

### 3: Install Required Dependencies
Upgrade `pip` and install all project dependencies:
```bash
pip install --upgrade pip
pip install -r requirements.txt
```
*(Alternatively, install the core packages directly: `pip install pandas==3.0.6 numpy==2.5.3 scipy==1.18.1 scikit-learn==1.9.1 matplotlib==3.11.2 seaborn==0.13.2 joblib==1.6.0 notebook ipykernel`)*

Register the virtual environment kernel with Jupyter:
```bash
python -m ipykernel install --user --name=bikevenv --display-name="Python (bikevenv)"
```

Alternatively, you can select the `bikevenv` kernel while running the notebook in Visual Studio Code.

### 3: Download the Deployment Dataset from Canvas
The later sections of the notebook use the Deployment dataset from Canvas to test the models. In order to run the notebook without failures, please:
1. Download the Deployment dataset ZIP from Canvas.
2. Extract the `DeploymentData` folder to the workspace root directory.

At the end of this step, your workspace should look like this:

```text
group21_HAR_submission/
├── group21.ipynb
├── README.md
├── requirements.txt
├── DeploymentData/
│  ├── Accelerometer.csv
│  ├── Gyroscope.csv
│  └── Gravity.csv
└── data/
   ├── Bumpy_1/ ... Bumpy_12/
   │   ├── Accelerometer.csv
   │   ├── Gyroscope.csv
   │   └── Gravity.csv
   ├── Smooth_1/ ... Smooth_10/
   │   ├── Accelerometer.csv
   │   ├── Gyroscope.csv
   │   └── Gravity.csv
   └── Normal_ride_1/ ... Normal_ride_12/
       ├── Accelerometer.csv
       ├── Gyroscope.csv
       └── Gravity.csv
```

### 4: Run the Notebook
1. Launch Visual Studio Code and launch [`group21.ipynb`](group21.ipynb).
2. Select the **Python (bikevenv)** kernel, and execute:
   > **Kernel** $\rightarrow$ **Restart Kernel and Run All Cells**

**Note:** The notebook automatically creates local directories (`models/`, `scalers/`, `hyperparameters/`) during runtime. Hyperparameter tuning checks for existing configurations and runs cleanly end-to-end.

---

## Python Version & Required Packages

The code in [`group21.ipynb`](group21.ipynb) has been developed and tested in an isolated Python environment.

### Python Version
* **Python 3.12.10** (compatible with Python 3.10+)

### Required Packages and Versions
| Package | Version | Purpose |
| :--- | :--- | :--- |
| **pandas** | `3.0.6` | Data manipulation, tabular structures, and CSV parsing |
| **numpy** | `2.5.3` | Array operations, numerical computing, and linear algebra |
| **scipy** | `1.18.1` | Digital signal processing (Butterworth filtering, Welch spectral analysis) |
| **scikit-learn** | `1.9.1` | Preprocessing, feature scaling, supervised & unsupervised ML models, metrics |
| **matplotlib** | `3.11.2` | Plotting sensor signals, feature distributions, and deployment outputs |
| **seaborn** | `0.13.2` | Statistical visualizations and confusion matrices |
| **joblib** | `1.6.0` | Serialization/saving of trained models, scalers, and tuned hyperparameters |
| **pathlib** | `1.0.1` | Cross-platform file system path handling (standard library / module) |

> **Note:** As specified in requirements, no external custom `.py` script modules are imported in the notebook. All pipeline code is self-contained within [`group21.ipynb`](group21.ipynb).

---

## Dataset Description

The dataset was collected by Group 21, using the free **Sensor Logger** mobile app (iOS and Android).

### 1. Data Collection Protocol
- **Sensor Logger Configuration:**
  - **Sensors Activated:** 
   - Accelerometer (Linear 3D acceleration)
   - Gyroscope (Angular velocity)
   - Gravity (3D gravitational direction vector)
  - **Sampling Frequency:** $100\text{ Hz}$ ($10\text{ ms}$ interval between readings).
  - **Standardisation:** Enabled in Sensor Logger to ensure consistency in calibration between operating systems.
  - All other sensors (magnetometer, proximity, etc.) were switched **OFF**.
- **Mounting and Placement:**
  - Standardized consistent device placement across all trials, across all devices, among all teammates.
    > Smartphone firmly tethered to the rear carrier of the cycle, facing upwards.


    > ![Orientation Schematic for Data Collection](./figures/phone_orientation.png)

    > **Motivation for this choice:** Captures true vibrations and jerks directly from cycle, without additional dampening / movement if the phone was placed elsewhere or attached to cyclist.
  - A **gravity projection step** is included in pre-processing to handle any device tilt across trials.

### 2. Structure of Datasets (`data/`)
The raw dataset comprises **34 individual recordings** partitioned into three categories:

1. **`Bumpy/` (12 recordings: `Bumpy_1` to `Bumpy_12`):**
   - Captured on rough, uneven bike lanes, paved surfaces with potholes, cracks, or brick pavers.
   - Assigned ground-truth label: `1` (Bumpy).
2. **`Smooth/` (10 recordings: `Smooth_1` to `Smooth_10`):**
   - Captured on standard, well-maintained smooth red asphalt cycling paths without noticeable defects.
   - Assigned ground-truth label: `0` (Smooth).
3. **`Normal_ride/` (12 recordings: `Normal_ride_1` to `Normal_ride_12`):**
   - Real-world commute recordings encompassing variable surfaces (transitions between smooth asphalt, pavers, and minor bumps).

**Each recording folder contains the (synchronized) CSV sensor data:**
- `Accelerometer.csv`: Timestamps (`seconds_elapsed`), Unix epoch time, and 3-axis linear acceleration ($x, y, z$).
- `Gyroscope.csv`: Timestamps and 3-axis angular velocity ($\omega_x, \omega_y, \omega_z$).
- `Gravity.csv`: Timestamps and gravitational acceleration components ($g_x, g_y, g_z$).
- `Metadata.csv`: Device metadata, platform, app version, and sample rates.
- **Miscellaneous data:** Location, Annotation and TotalAcceleration are by-products of the net data collected using the app.

---
**Last Updated:** October 4, 2026.