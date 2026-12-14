# Perceived Fatigue Monitor & Predictor

*[Leer en Español](README.es.md)*

Interactive Data Science web application that estimates daily fatigue levels (1–5 scale) based on daily habits and physical workload—protein intake, sleep hours, shift type, and training minutes—and stores each user's real history in a cloud database.

**Live Demo:** [Open Streamlit App](https://predictor-fatiga-afapena.streamlit.app/)

## Tech Stack
* **Language & Data Analysis:** Python, Pandas
* **Machine Learning:** Scikit-learn (`LinearRegression`)
* **Frontend & Deployment:** Streamlit Community Cloud
* **Cloud Database:** Supabase (PostgreSQL consumed via REST Data API with `requests`)
* **Version Control:** Git & GitHub (semantic versioning `v1.0`, `v1.1`, `v1.2`)

## Key Features
* **Real-Time Simulation:** Interactive sliders to predict both exact and rounded daily fatigue scores.
* **Multi-User Tracking:** Persistent daily logging filtered by user alias.
* **Analytics Dashboard:** Automated KPIs (logged days, average fatigue, average sleep), time-series trend chart, and historical table.
* **Bilingual Interface:** Built-in English / Spanish language selector in the sidebar.
* **Hybrid Storage Fallback:** Connects to Supabase via `st.secrets` in production and automatically falls back to a local CSV (`mis_turnos.csv`) when run locally without credentials.

## Project Evolution
* **`v1.0`:** Initial linear regression model, Streamlit UI, and local CSV persistence.
* **`v1.1`:** Migrated storage to cloud PostgreSQL (Supabase) via REST API with secure credential management.
* **`v1.2`:** Added bilingual support (EN / ES) and English documentation.

## Run Locally
```bash
git clone [https://github.com/AFAPena/proyecto-fatiga-ds.git](https://github.com/AFAPena/proyecto-fatiga-ds.git)
cd proyecto-fatiga-ds
pip install -r requirements.txt
streamlit run app_fatiga.py
```