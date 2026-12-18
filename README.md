<div align="center">

# CardioSense AI

**Predicting cardiovascular risk before it matters.**

A machine learning system that estimates a patient's risk of heart disease from 13 routine clinical measurements, with a web dashboard, a Streamlit app, and a command-line tool.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Random_Forest-F7931E?logo=scikitlearn&logoColor=white)
![Next.js](https://img.shields.io/badge/Next.js-16-000000?logo=nextdotjs&logoColor=white)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-Database-003B57?logo=sqlite&logoColor=white)

</div>

> **Academic project.** Built as a Semester 5 Machine Learning project at Lokmanya Tilak College of Engineering. CardioSense AI is an educational screening demo, **not a medical device** and not a substitute for professional diagnosis. See [Limitations](#limitations-and-responsible-use).

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [System Architecture](#system-architecture)
- [The Machine Learning Pipeline](#the-machine-learning-pipeline)
- [Getting Started](#getting-started)
- [Retraining the Model](#retraining-the-model)
- [API Reference](#api-reference)
- [Database](#database)
- [Project Structure](#project-structure)
- [Limitations and Responsible Use](#limitations-and-responsible-use)
- [Future Work](#future-work)
- [Team](#team)
- [Acknowledgements](#acknowledgements)

## Overview

Cardiovascular disease is among the leading causes of death worldwide, and early warning signs are often visible in measurements taken during a routine check-up. CardioSense AI turns those measurements into a single, easy-to-read risk score.

A user enters 13 clinical values (age, blood pressure, cholesterol, ECG results, and so on). A trained **Random Forest** classifier returns the probability of heart disease, which is grouped into a **Low**, **Moderate**, or **High** risk tier and shown alongside the specific readings that raised concern.

The project covers the full workflow: data preparation, model training and benchmarking, model export, a web application with an API, and persistent logging of results.

## Features

- **Risk prediction** — probability of heart disease (0–100%) from 13 clinical inputs.
- **Three risk tiers** — Low, Moderate, and High, with matching guidance text.
- **Flagged risk factors** — highlights readings such as high blood pressure, high cholesterol, ST depression, exercise-induced angina, and raised fasting glucose.
- **Model benchmarking** — Logistic Regression and Random Forest compared on accuracy, recall, and ROC-AUC.
- **Three ways to use it**
  - Interactive web dashboard built with Next.js and React
  - Streamlit app with a live risk gauge
  - Command-line predictor that accepts JSON
- **Instant, Python-free inference** — the trained forest is exported to JSON and evaluated directly in JavaScript, so the web app needs no Python runtime. Predictions from the JavaScript engine match the Python model exactly on the project's test profiles.
- **Preset patient profiles** — one-click Low, Moderate, and High risk examples.
- **Audit history** — every assessment is stored in SQLite and can be reviewed in the app.
- **Specialist directory and appointment booking** — a demonstration of how a risk result could lead to a follow-up. Bookings are only saved to the local database; no real appointments or emails are made.
- **Automated sanity tests** — assertions that the three preset profiles land in their expected risk bands.

<!-- Add screenshots here, e.g. ![Dashboard](docs/dashboard.png) -->

## System Architecture

```mermaid
flowchart LR
    A["heart.csv<br/>303 patients"] --> B["train.py<br/>scale, train, evaluate"]
    B --> C[("models/*.pkl")]
    C --> D["export_model_to_json.py"]
    D --> E[("model_bundle.json")]
    C --> F["app.py<br/>Streamlit app"]
    C --> G["predict_cli.py<br/>Command line"]
    E --> H["Next.js API<br/>/api/predict"]
    H --> I["Web dashboard"]
    H --> J[("SQLite<br/>cardiosense.db")]
```

Training happens once in Python with scikit-learn. The Streamlit app and CLI load the saved `.pkl` files directly. For the web app, `export_model_to_json.py` converts the 100 decision trees and the scaler into a single JSON file that `lib/predict.js` walks through at request time.

## The Machine Learning Pipeline

### Dataset

The model is trained on the **Cleveland Heart Disease dataset** (UCI Machine Learning Repository), stored in [`data/heart.csv`](data/heart.csv).

| Property | Value |
| --- | --- |
| Patients | 303 |
| Input features | 13 |
| Missing values | None |
| Disease present | 138 (45.5%) |
| Disease absent | 165 (54.5%) |

In the raw CSV the label is reversed (`1` means *no* disease). `train.py` flips it so that **1 = disease present**, which means `predict_proba(X)[:, 1]` is directly the risk probability.

### Input features

Coding follows the labels used in the app.

| Feature | Description | Values |
| --- | --- | --- |
| `age` | Age in years | numeric |
| `sex` | Biological sex | 1 = male, 0 = female |
| `cp` | Chest pain type | 0 typical angina, 1 atypical angina, 2 non-anginal, 3 asymptomatic |
| `trestbps` | Resting blood pressure (mm Hg) | numeric |
| `chol` | Serum cholesterol (mg/dl) | numeric |
| `fbs` | Fasting blood sugar above 120 mg/dl | 1 = yes, 0 = no |
| `restecg` | Resting ECG result | 0 normal, 1 ST-T wave abnormality, 2 left ventricular hypertrophy |
| `thalach` | Maximum heart rate achieved (bpm) | numeric |
| `exang` | Exercise-induced angina | 1 = yes, 0 = no |
| `oldpeak` | ST depression induced by exercise | numeric |
| `slope` | Slope of the peak-exercise ST segment | 0 upsloping, 1 flat, 2 downsloping |
| `ca` | Major vessels coloured by fluoroscopy | 0–3 |
| `thal` | Thalassemia status | 1 normal, 2 fixed defect, 3 reversible defect |

### Preprocessing and training

1. Invert the target so that 1 means disease present.
2. Split into **80% training / 20% test** (stratified, `random_state=42`), giving 242 training and 61 test patients.
3. Standardise the five continuous features (`age`, `trestbps`, `chol`, `thalach`, `oldpeak`) with `StandardScaler`, fitted on the training set only to avoid data leakage.
4. Train and compare two models:
   - **Logistic Regression**, default settings
   - **Random Forest**, 100 trees, `max_depth=5`
5. Save the Random Forest, the scaler, and the feature order to `models/`.

### Results

Evaluated on the 61 held-out test patients (28 with disease, 33 without):

| Model | Accuracy | Recall | ROC-AUC |
| --- | --- | --- | --- |
| Logistic Regression | 85.25% | 82.14% | 92.53% |
| **Random Forest (deployed)** | 80.33% | 71.43% | 91.88% |

Both models separate the classes well (ROC-AUC above 91%). With only 61 test patients, one patient is worth about 1.6 percentage points, so the gap between the two models is small, only three more correct predictions out of 61 for Logistic Regression. These figures should be read as a prototype benchmark rather than a final ranking. Recall is the metric to watch for a screening tool, because a missed case costs more than a false alarm.

### Risk tiers

The predicted probability is mapped to a tier:

| Probability | Tier | Guidance shown |
| --- | --- | --- |
| below 35% | **Low** | Values within normal ranges; continue routine screening. |
| 35% to under 65% | **Moderate** | Monitoring and lifestyle changes advised. |
| 65% and above | **High** | Specialist evaluation recommended. |

A binary prediction of "disease" is reported when the probability is 50% or higher.

### Flagged risk factors

Alongside the score, the web app lists readings that cross common clinical cut-offs, such as resting blood pressure of 140 mm Hg or more, cholesterol of 240 mg/dl or more, ST depression of 2.0 or more, exercise-induced angina, raised fasting glucose, and typical anginal chest pain. These are **simple rule-based flags**, not an explanation of how the model reached its score.

## Getting Started

Clone the repository first:

```bash
git clone https://github.com/Sashi2512/CardioSense_AI.git
cd CardioSense_AI
```

### Option A: Web dashboard (Next.js)

**Requirements:** Node.js 22.13 or later (the app uses the built-in `node:sqlite` module).

```bash
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000). The trained model is already included as `models/model_bundle.json`, so Python is not required for this option.

For a production build:

```bash
npm run build
npm start
```

### Option B: Streamlit app

**Requirements:** Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

### Option C: Command line

```bash
python predict_cli.py '{"age":55,"sex":1,"cp":2,"trestbps":130,"chol":250,"fbs":0,"restecg":0,"thalach":150,"exang":0,"oldpeak":1.0,"slope":1,"ca":0,"thal":2}'
```

```json
{"prediction": 0, "probability": 18.7, "risk_tier": "LOW"}
```

Run it with no arguments to use a built-in sample patient.

## Retraining the Model

```bash
pip install -r requirements.txt

python train.py                  # trains, prints metrics, saves models/*.pkl
python export_model_to_json.py   # regenerates models/model_bundle.json for the web app
python test_prediction.py        # checks the three preset profiles
```

Run `export_model_to_json.py` after every retrain. The web app reads the JSON bundle, not the `.pkl` files, so skipping this step leaves the website on the old model.

`test_prediction.py` asserts that the High-risk preset scores above 75%, the Low-risk preset below 25%, and the Moderate preset between 35% and 65%. With the included model it reports 92.90%, 4.25%, and 48.61%.

## API Reference

### `POST /api/predict`

Scores one patient and saves the result.

**Request**

```json
{
  "age": 64, "sex": 1, "cp": 0, "trestbps": 160, "chol": 285,
  "fbs": 1, "restecg": 2, "thalach": 108, "exang": 1,
  "oldpeak": 3.2, "slope": 1, "ca": 2, "thal": 3
}
```

Any missing field falls back to a default value.

**Response** (abridged)

```json
{
  "success": true,
  "id": 10,
  "prediction": 1,
  "probability": 92.9,
  "risk_tier": "HIGH",
  "risk_factors": [
    { "name": "Hypertensive BP", "value": "160 mm Hg", "severity": "high" },
    { "name": "Hypercholesterolemia", "value": "285 mg/dL", "severity": "high" },
    { "name": "Pronounced ST Depression", "value": "3.2 mm", "severity": "high" }
  ],
  "timestamp": "2026-12-18T09:00:00.000Z"
}
```

### `GET /api/history`

Returns the 10 most recent assessments.

### `POST /api/appointments` and `GET /api/appointments`

Create a demonstration booking (`patientName`, `patientEmail`, `appointmentDate`, and `appointmentTime` are required), or list the latest bookings.

## Database

`cardiosense.db` (SQLite) is created automatically on first use.

| Table | Stores |
| --- | --- |
| `predictions` | Timestamp, all 13 inputs, risk score, risk tier |
| `appointments` | Timestamp, doctor, patient name and email, date, time, notes, status |

> The app logs every assessment to this database. Do not enter real patient data.

## Project Structure

```text
CardioSense_AI/
├── app/                        # Next.js App Router
│   ├── page.jsx                #   Dashboard page
│   ├── layout.js
│   └── api/
│       ├── predict/route.js    #   Risk prediction endpoint
│       ├── history/route.js    #   Assessment history endpoint
│       └── appointments/route.js
├── components/                 # React UI (hero, survey form, verdict, gauge, modals)
├── lib/
│   ├── predict.js              # Random Forest inference in JavaScript
│   └── db.js                   # SQLite data layer
├── models/
│   ├── heart_model.pkl         # Trained Random Forest
│   ├── scaler.pkl              # Fitted StandardScaler
│   ├── feature_names.pkl       # Feature order
│   └── model_bundle.json       # Forest and scaler exported for JavaScript
├── data/
│   └── heart.csv               # Cleveland dataset (303 patients)
├── train.py                    # Training and benchmarking
├── export_model_to_json.py     # .pkl to JSON exporter
├── predict_cli.py              # Command-line predictor
├── test_prediction.py          # Preset sanity tests
├── app.py                      # Streamlit app
├── public/                     # Images
└── requirements.txt            # Python dependencies
```

## Limitations and Responsible Use

CardioSense AI is a learning project, and its results should be treated that way.

- **Small, single-source dataset.** Training uses 303 patients from one study. The model has not been validated on other hospitals, regions, or populations.
- **Small test set.** Metrics come from one 61-patient split. Cross-validation and confidence intervals would give a more reliable estimate.
- **Uncalibrated probabilities.** The percentage is the forest's vote share, not a clinically calibrated chance of disease, and the tier cut-offs are heuristic.
- **Some inputs need clinical tests.** Features such as `ca` and `thal` come from specialised procedures and are not available from a routine check-up.
- **Not a diagnostic tool.** The output cannot replace a doctor's assessment. In an emergency, contact local emergency services.

## Future Work

- [ ] k-fold cross-validation and hyperparameter tuning for a fairer model comparison
- [ ] Probability calibration and confidence intervals
- [ ] Explainability for each prediction, such as SHAP values
- [ ] Evaluation on additional heart-disease datasets
- [ ] More gradient-boosting and ensemble models
- [ ] Authentication and privacy controls for stored data
- [ ] Containerised deployment

## Team

Lokmanya Tilak College of Engineering

| Name | Role |
| --- | --- |
| Sanchit Shingole | Principal AI Architect and Project Lead |
| Atharva Bane | Lead Research and Diagnostics Specialist |
| Bhakti Bhoir | Clinical Informatics and Data Systems |
| Bhumika Jadhav | Healthcare AI Solutions Specialist |

## Acknowledgements

- The [UCI Machine Learning Repository](https://archive.ics.uci.edu/) and the researchers behind the Cleveland Heart Disease dataset
- [scikit-learn](https://scikit-learn.org/), [Next.js](https://nextjs.org/), [Streamlit](https://streamlit.io/), and [Plotly](https://plotly.com/)

---

<div align="center">

*This software is an investigational decision-support demo. It does not provide medical advice.*

</div>
