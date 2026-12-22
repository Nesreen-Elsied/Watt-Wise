# ⚡ Watt-Wise
### Smart Energy Consumption Monitoring & Prediction System

Watt-Wise is an intelligent energy management system that uses Machine Learning to monitor electricity consumption, detect unusual energy usage, predict future consumption, and provide recommendations to help users reduce energy waste and improve energy efficiency.

The project integrates Machine Learning models with a backend API and an interactive web dashboard to transform energy consumption data into meaningful insights.

---

## 🎯 Project Objectives

- Monitor electricity consumption and provide clear usage insights.
- Predict future energy consumption using Machine Learning.
- Detect abnormal consumption patterns and potential energy anomalies.
- Provide smart recommendations to reduce energy waste.
- Visualize energy consumption trends through an interactive dashboard.

## ✨ Key Features

### 1. Energy Overview
- Display important energy consumption statistics.
- Monitor average and overall electricity usage.
- Visualize consumption patterns and trends.

### 2. Anomaly Detection
- Identify unusual electricity consumption patterns.
- Display detected anomalies.
- Visualize anomaly detection results to help users understand abnormal usage.

### 3. Energy Forecasting
- Predict future electricity consumption using a Machine Learning model.
- Generate next 24-hour consumption forecasts.
- Display predicted consumption through interactive visualizations.

### 4. Smart Recommendations
- Analyze energy consumption patterns.
- Identify potential opportunities to save energy.
- Provide actionable recommendations based on consumption data.

## 🏗️ System Architecture

Watt-Wise consists of three main components:

1. **Frontend Dashboard:** An interactive web interface that displays energy statistics, anomaly detection results, forecasts, and recommendations.
2. **ASP.NET Core Backend:** Handles API requests and connects the frontend dashboard with the Machine Learning service.
3. **Python Machine Learning Service:** Uses trained Machine Learning models to perform energy forecasting and anomaly detection.

### Architecture Flow

```text
        User
         |
         v
  Web Dashboard
   (HTML, CSS, JS)
         |
         v
   ASP.NET Backend
      (Web API)
         |
         v
  Python ML Service
      (FastAPI)
         |
         v
  Machine Learning Models
         |
         v
  Predictions & Results
         |
         v
   Dashboard Display
```

## 🛠️ Technologies Used

| Component | Technologies |
|---|---|
| Frontend | HTML, CSS, JavaScript |
| Backend | C#, ASP.NET Core Web API |
| Machine Learning | Python |
| ML API | FastAPI, Uvicorn |
| ML Libraries | Scikit-learn, Pandas, NumPy |
| Data Visualization | JavaScript |
| Communication | REST APIs |

## 🤖 Machine Learning

The project uses Machine Learning techniques to analyze electricity consumption data.

### Energy Forecasting
- **Algorithm:** Random Forest Regressor.
- Predicts future energy consumption based on historical consumption patterns.
- Uses historical readings and time-based features.
- Applies chronological training and testing to preserve the time-series order.

### Anomaly Detection
- Identifies unusual electricity consumption behavior.
- Analyzes consumption patterns to detect potential anomalies.

### Data Preprocessing
The dataset undergoes several preprocessing steps:

- Handling missing values.
- Combining date and time information.
- Sorting records chronologically.
- Removing duplicate records.
- Aggregating minute-level readings into hourly consumption data.
- Removing invalid and impossible voltage readings.
- Preparing time-based and lag features for forecasting.

## 🚀 Getting Started

### Prerequisites

Make sure you have installed:

- Python 3.13 or a compatible version.
- .NET SDK compatible with the backend project.
- Visual Studio.
- Visual Studio Code.
- A modern web browser.

### Installation

**1. Clone the repository**

```bash
git clone YOUR_REPOSITORY_URL
cd Watt-Wise
```

**2. Set up the Machine Learning service**

Navigate to the Python ML service directory and install the required dependencies:

```bash
pip install -r requirements.txt
```

Make sure the trained Machine Learning model files are available in the expected model paths.

Start the FastAPI service:

```bash
uvicorn main:app --reload --port 8000
```

**3. Run the ASP.NET Backend**

- Open the backend project in Visual Studio.
- Restore the required NuGet packages.
- Make sure the Python service URL is configured correctly.
- Run the ASP.NET Core Web API.

The backend is configured to run at:

```text
http://localhost:5066
```

**4. Run the Frontend Dashboard**

Navigate to the dashboard directory and run:

```bash
python -m http.server 3000
```

Open the dashboard in your browser:

```text
http://localhost:3000
```

**5. Run the complete system**

Alternatively, use the provided startup batch file:

```text
start_wattwise.bat
```

This file is intended to simplify starting the project components.

## 🔗 API Endpoints

The backend exposes the following API endpoints:

| Endpoint | Description |
|---|---|
| `/api/overview` | Retrieves energy overview statistics. |
| `/api/anomalies?limit=10` | Retrieves detected energy anomalies. |
| `/api/anomaly-chart` | Retrieves anomaly visualization data. |
| `/api/forecast` | Generates energy consumption forecasts. |
| `/api/forecast/next24` | Retrieves the next 24-hour forecast. |
| `/api/recommendations` | Retrieves energy-saving recommendations. |

## 📊 Dashboard Sections

The Watt-Wise dashboard includes:

- **Overview:** Displays general energy consumption information.
- **Anomaly Detection:** Highlights unusual consumption patterns.
- **Forecasting:** Predicts upcoming electricity consumption.
- **Recommendations:** Provides suggestions for better energy management.

## 🎯 Expected Outcomes

Watt-Wise aims to help users:

- Understand their electricity consumption.
- Identify unusual energy usage.
- Anticipate future consumption.
- Make informed energy
