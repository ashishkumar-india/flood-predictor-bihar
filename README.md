# Bihar Flood Early Warning Visualization System

A professional-grade Streamlit dashboard for flood risk prediction and visualization using machine learning, designed for disaster management agencies and government use.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)
![ML](https://img.shields.io/badge/ML-Scikit--Learn-orange.svg)

---

## Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Architecture](#-architecture)
- [Installation](#-installation)
- [Running the Application](#-running-the-application)
- [Google Colab Setup](#-google-colab-setup)
- [Usage Guide](#-usage-guide)
- [Model Information](#-model-information)
- [Limitations](#-limitations)
- [Future Enhancements](#-future-enhancements)

---

## Overview

This flood early warning system uses a trained machine learning model to predict flood risk in Bihar based on weather parameters. The system provides:

- **Real-time risk assessment** based on user inputs
- **Interactive visualizations** for data analysis
- **District-wise flood alerts** with color-coded risk levels
- **Historical trend analysis** for informed decision-making

### Target Users
- Bihar State Disaster Management Authority
- District Administration Offices
- National Disaster Response Force
- Research Institutions
- NGOs working in disaster management

---

## 📸 Screenshots

### Risk Assessment Dashboard
![Risk Assessment](screenshots/risk_assessment.png)

### Analytics & Feature Importance
![Analytics](screenshots/analytics.png)

### District-wise Flood Risk Map
![District Map](screenshots/district_map.png)

---

## Features

### 1. Risk Assessment
- **Gauge Chart**: Visual representation of flood risk probability (0-100%)
- **Risk Classification**: Low (Green), Medium (Orange), High (Red)
- **Real-time Updates**: Instant predictions as you adjust parameters

### 2. User Input Controls
| Parameter | Range | Description |
|-----------|-------|-------------|
| Rainfall | 0-500 mm | Average rainfall amount |
| Air Pressure | 980-1030 hPa | Atmospheric pressure |
| Wind Speed | 0-100 km/h | Average wind speed |
| Temperature | 10-45°C | Average temperature |
| Elevation | 20-150 m | Height above sea level |

### 3. Visualizations
- **Rainfall vs Flood Risk**: S-curve showing risk increase with rainfall
- **Feature Importance**: Bar chart showing model feature weights
- **Historical Trends**: 10-year flood event timeline
- **District Risk Map**: All 38 Bihar districts with risk scores

### 4. District-wise Alerts
- Color-coded risk levels for each district
- Automatic identification of high-risk zones
- Summary statistics for quick assessment

---

##  Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    USER INTERFACE (Streamlit)               │
├─────────────────────────────────────────────────────────────┤
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐  │
│  │   Sidebar   │  │    Tabs     │  │   Visualizations    │  │
│  │   Inputs    │  │  Navigation │  │     (Plotly)        │  │
│  └─────────────┘  └─────────────┘  └─────────────────────┘  │
├─────────────────────────────────────────────────────────────┤
│                    PREDICTION ENGINE                         │
│  ┌─────────────────────────────────────────────────────────┐│
│  │  Trained ML Model (bihar_flood_model.pkl)               ││
│  │  - Load model using pickle                              ││
│  │  - Process input features                               ││
│  │  - Generate predictions & probabilities                 ││
│  └─────────────────────────────────────────────────────────┘│
├─────────────────────────────────────────────────────────────┤
│                    DATA LAYER                                │
│  ┌─────────────────────────────────────────────────────────┐│
│  │  - Weather parameters from UI                           ││
│  │  - Historical flood data                                ││
│  │  - District information                                 ││
│  └─────────────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────────────┘
```

---

##  Installation

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)

### Step 1: Clone/Download Files
Ensure you have these files in your project directory:
```
project/
├── flood_dashboard.py      # Main application
├── bihar_flood_model.pkl   # Trained ML model
├── requirements.txt        # Dependencies
└── README.md              # This file
```

### Step 2: Create Virtual Environment (Recommended)
```bash
# Windows
python -m venv flood_env
flood_env\Scripts\activate

# Linux/Mac
python3 -m venv flood_env
source flood_env/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

Or install individually:
```bash
pip install streamlit pandas numpy plotly scikit-learn openpyxl
```

---

##  Running the Application

### Local Execution

```bash
# Navigate to project directory
cd e:\hug

# Run the Streamlit app
streamlit run flood_dashboard.py
```

The application will open in your default browser at `http://localhost:8501`

### Alternative Port
```bash
streamlit run flood_dashboard.py --server.port 8080
```

---

##  Google Colab Setup

### Option 1: Using ngrok (Recommended)

```python
# Cell 1: Install dependencies
!pip install streamlit pandas numpy plotly scikit-learn pyngrok

# Cell 2: Upload your files
from google.colab import files
uploaded = files.upload()  # Upload flood_dashboard.py and bihar_flood_model.pkl

# Cell 3: Run the app with ngrok
from pyngrok import ngrok

# Get your authtoken from https://dashboard.ngrok.com/
!ngrok authtoken YOUR_AUTH_TOKEN

# Start the app
!streamlit run flood_dashboard.py &>/dev/null &

# Create tunnel
public_url = ngrok.connect(8501)
print(f"Click this link to open the app: {public_url}")
```

### Option 2: Using localtunnel

```python
# Cell 1: Install
!pip install streamlit pandas numpy plotly scikit-learn
!npm install localtunnel

# Cell 2: Upload files
from google.colab import files
uploaded = files.upload()

# Cell 3: Get public IP
import urllib
print("Password/Endpoint IP:", urllib.request.urlopen('https://ipv4.icanhazip.com').read().decode('utf8').strip())

# Cell 4: Run app with tunnel
!streamlit run flood_dashboard.py &>/content/logs.txt &
!npx localtunnel --port 8501
```

---

##  Usage Guide

### Step 1: Adjust Weather Parameters
Use the sidebar sliders to input current weather conditions:
- **Rainfall**: Higher values increase flood risk
- **Air Pressure**: Lower pressure indicates storm conditions
- **Wind Speed**: Affects rainfall distribution
- **Temperature**: Influences evaporation rates
- **Elevation**: Lower areas are more vulnerable

### Step 2: Select District
Choose a specific Bihar district from the dropdown menu.

### Step 3: View Predictions
Navigate through tabs to see:
- **Risk Assessment**: Current flood risk probability
- **Analytics**: Feature importance and trends
- **District Map**: Risk levels across all districts
- **Information**: System details and emergency contacts

### Step 4: Interpret Results
| Risk Level | Probability | Action |
|------------|-------------|--------|
| 🟢 Low | 0-30% | Normal operations |
| 🟡 Medium | 30-70% | Monitor conditions |
| 🔴 High | 70-100% | Activate emergency protocols |

---

## Model Information

### Loading the Model
```python
import pickle

# Load the trained model
with open('bihar_flood_model.pkl', 'rb') as file:
    model = pickle.load(file)

# Make predictions
features = [[rainfall, air_pressure, wind_speed, avg_temp, elevation]]
prediction = model.predict(features)
probability = model.predict_proba(features)[0][1]
```

### Expected Feature Order
1. Rainfall (mm)
2. Air Pressure (hPa)
3. Wind Speed (km/h)
4. Average Temperature (°C)
5. Elevation (m)

### Model Output
- **prediction**: 0 (Low Risk) or 1 (High Risk)
- **probability**: Float between 0.0 and 1.0

---

## Limitations

### Technical Limitations
1. **No Real-time Data**: Relies on manual input, not live weather feeds
2. **Static Model**: Requires periodic retraining with new data
3. **Limited Geography**: Only covers Bihar's 38 districts
4. **Single Point Prediction**: No temporal forecasting (e.g., 24-hour, 48-hour)

### Data Limitations
1. **Historical Bias**: Model trained on past data may not capture new patterns
2. **Missing Factors**: Doesn't include river levels, dam releases, soil moisture
3. **Spatial Resolution**: District-level, not village or block-level

### Operational Limitations
1. **Not a Replacement**: Should supplement, not replace, official warnings
2. **Internet Required**: Web-based application needs connectivity
3. **No Offline Mode**: Cannot function without running server

---

## Future Enhancements

### Short-term (3-6 months)
- [ ] Real-time weather API integration (OpenWeatherMap, IMD)
- [ ] Automated email/SMS alerts for high-risk predictions
- [ ] User authentication for administrative access
- [ ] Export reports as PDF

### Medium-term (6-12 months)
- [ ] Integration with river water level sensors
- [ ] Satellite imagery analysis for flood extent mapping
- [ ] Mobile-responsive design improvements
- [ ] Multi-language support (Hindi, Bhojpuri)

### Long-term (1+ years)
- [ ] Deep learning models (LSTM, Transformer) for temporal predictions
- [ ] Integration with IoT sensors across districts
- [ ] Drone imagery analysis for damage assessment
- [ ] Full integration with Bihar SDMA systems
- [ ] Android/iOS mobile application

---

## 📞 Support & Contact

### Emergency Numbers
| Service | Contact |
|---------|---------|
| Bihar SDMA | 1070 |
| NDRF | 1800-1800-1070 |
| District Control | 112 |
| Fire Services | 101 |

### Technical Support
For technical issues with this application, please contact your IT administrator.

---

## 📄 License

This project is developed for educational and research purposes. For production deployment in government systems, appropriate approvals and security audits are required.

---

**Disclaimer**: This system provides risk estimates based on machine learning predictions. Always follow official government warnings and advisories from SDMA and IMD.
