# 🧬 ClinicalOps India – Clinical Trial Recruitment & Adherence Monitoring System

A modern AI-powered Clinical Trial Operations dashboard built using **Streamlit**, **Machine Learning**, and **Interactive Data Visualization** to help research organizations monitor patient recruitment, adherence, and overall trial performance across multiple clinical sites.

## 🌐 Live Demo

**Application:** https://clinicalopstrail-india.streamlit.app/

---

## 📌 Overview

ClinicalOps India is an end-to-end analytics dashboard designed to simulate real-world clinical trial monitoring. The application enables researchers, sponsors, and clinical operations teams to:

- Monitor patient recruitment progress
- Track medication adherence
- Evaluate site performance
- Analyze data quality
- Predict patient dropout risk using Machine Learning
- Generate interactive visual reports

The project demonstrates how AI and analytics can improve operational efficiency in clinical research.

---

## ✨ Features

### 📊 Interactive Dashboard
- Real-time KPI cards
- Patient recruitment tracking
- Enrollment progress monitoring
- Site-wise performance analysis
- Interactive charts powered by Plotly

### 🧬 Patient Adherence Monitoring
- Medication adherence tracking
- Missed visit analysis
- Visit completion statistics
- Patient compliance monitoring

### 🤖 Machine Learning
- Random Forest classifier
- Patient dropout risk prediction
- ROC-AUC model evaluation
- Feature preprocessing pipeline
- Missing value handling

### 📁 Data Management
- Upload custom CSV datasets
- Preview uploaded data
- Automatic data validation
- Data quality monitoring

### 📈 Analytics & Visualization
- Interactive Plotly graphs
- Trend analysis
- Site comparisons
- Recruitment metrics
- Data quality dashboards

---

## 🛠️ Tech Stack

| Category | Technologies |
|----------|--------------|
| Frontend | Streamlit |
| Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Visualization | Plotly |
| Model | Random Forest Classifier |
| Deployment | Streamlit Community Cloud |

---

## 📂 Project Structure

```
clinicalops_trail/
│
├── app.py                      # Application entrypoint & page router
├── requirements.txt
├── README.md
│
├── .streamlit/
│   └── config.toml             # Clinical light theme configuration
│
├── src/
│   ├── config.py               # Site metadata, theme colors, constants & ML features
│   ├── state.py                # Session state initialization
│   ├── data/
│   │   ├── models.py           # Typed dataset containers
│   │   ├── loader.py           # CSV loading & upload parsing
│   │   ├── generator.py        # Synthetic fallback data generator
│   │   └── filters.py          # Sidebar filter application
│   ├── ml/
│   │   ├── features.py         # Patient-level feature engineering
│   │   └── model.py            # Random Forest training, scoring & what-if prediction
│   ├── ui/
│   │   ├── styles.py           # Custom CSS styling
│   │   ├── charts.py           # Plotly layout helpers
│   │   ├── components.py       # Shared UI widgets
│   │   └── sidebar.py          # Navigation & global filters
│   └── pages/
│       ├── enrollment.py       # Enrollment Overview
│       ├── funnel.py           # Recruitment Funnel
│       ├── leaderboard.py      # Site Leaderboard
│       ├── patient_risk.py     # Patient Risk & Adherence
│       ├── patient_explorer.py # Patient Explorer
│       ├── ml_studio.py        # ML Model Studio
│       └── data_manager.py     # Data Manager
│
└── data/
    ├── dim_patient.csv
    ├── fact_visits.csv
    ├── fact_screening_enrollment.csv
    └── fact_data_quality.csv
```

---

## 🚀 Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/clinicalops_trail.git
```

### 2. Navigate to the project

```bash
cd clinicalops_trail
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

**Windows**

```bash
venv\Scripts\activate
```

**Linux / macOS**

```bash
source venv/bin/activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run app.py
```

The application will open at:

```
http://localhost:8501
```

---

## 📊 Dataset

The project uses simulated clinical trial datasets including:

- Patient demographics
- Enrollment records
- Visit schedules
- Medication adherence
- Data quality metrics
- Site performance information

The dashboard supports uploading custom datasets for analysis.

---

## 🤖 Machine Learning Workflow

1. Load clinical trial datasets
2. Clean and preprocess data
3. Handle missing values
4. Feature engineering
5. Train Random Forest classifier
6. Evaluate model performance using ROC-AUC
7. Predict patient dropout risk
8. Display results through interactive dashboards

---

## 📷 Dashboard Highlights

- 📊 Executive KPI Dashboard
- 🏥 Site Performance Monitoring
- 👥 Patient Recruitment Tracking
- 💊 Medication Adherence Analytics
- ⚠️ Dropout Risk Prediction
- 📈 Interactive Visualizations
- 📁 CSV Upload & Data Preview
- ✅ Data Quality Assessment

---

## 🎯 Use Cases

- Clinical Research Organizations (CROs)
- Pharmaceutical Companies
- Healthcare Analytics
- Clinical Trial Monitoring
- Research Institutes
- Medical Data Analysis
- AI in Healthcare Demonstrations

---

## 📦 Python Libraries

- Streamlit
- Pandas
- NumPy
- Plotly
- Scikit-learn

---

## 🔮 Future Improvements

- LLM-powered Clinical Assistant
- Automated report generation
- Multi-user authentication
- Real-time database integration
- Email notifications
- Predictive enrollment forecasting
- Patient timeline visualization
- Clinical trial management APIs

---

## 👨‍💻 Author

**Priyanshu Kumar**

B.Tech Computer Science Engineering (Cyber Security)

Passionate about AI, Data Analytics, Healthcare Technology, and Cybersecurity.

---

## ⭐ Live Application

👉 https://clinicalopstrail-india.streamlit.app/

If you found this project useful, consider giving it a ⭐ on GitHub.
