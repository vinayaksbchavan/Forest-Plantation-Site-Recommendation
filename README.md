# 🌳 Forest Plantation Site Recommendation System

An ML-powered web application that classifies geospatial sites into suitability categories for forest plantation, with landslide risk assessment and tree species recommendations across 6 ecological zones.

## 📌 Overview
This system uses a hybrid approach — combining 90% expert ecological rules with 10% Machine Learning (XGBoost) — to recommend optimal plantation sites based on geospatial and environmental data. Built as a full-stack application with a FastAPI backend and interactive web interface.

## 🚀 Tech Stack
- **Language:** Python
- **ML Model:** XGBoost Classifier + Random Forest
- **Backend:** FastAPI (7 REST API endpoints)
- **Visualization:** Plotly, Folium (interactive maps)
- **Libraries:** Pandas, NumPy, Scikit-learn, ReportLab
- **Frontend:** HTML, Jinja2 Templates

## 🛠️ Features
- Classifies plantation sites into suitability categories (High / Medium / Low)
- Landslide risk assessment based on slope and precipitation data
- Human disturbance risk based on village distance and road density
- Tree species recommendation across 6 ecological zones
- Interactive Folium maps for location-based site visualization
- Automated PDF report generation with embedded Plotly charts
- REST API with 7 endpoints for full system integration

## 📊 How It Works
1. Upload geospatial CSV data (elevation, slope, soil depth, forest cover, etc.)
2. System applies ecological rules + XGBoost model to classify each site
3. Results displayed on interactive map with suitability scores
4. Download automated PDF report with charts and recommendations

## 🏃 How to Run
```bash
# Install dependencies
pip install -r requirements.txt

# Start the application
python main.py
# OR
./start.sh
```
Then open `http://localhost:8000` in your browser.

## 📁 Project Structure
```
├── main.py                          # FastAPI app & API endpoints
├── plantation_system.py             # ML model & recommendation logic
├── requirements.txt                 # Dependencies
├── templates/index.html             # Frontend UI
├── static/site_map.html             # Interactive Folium map
├── forest_plantation_realistic_5000.csv  # Dataset (5000 sites)
```

## 👤 Author
https://www.linkedin.com/in/vinayak-chavanit/
**Vinayak Chavan**  
MSc Data Science & Big Data Analytics — MIT World Peace University  
[LinkedIn](https://www.linkedin.com/in/vinayaksbchavan) | [GitHub](https://github.com/vinayaksbchavan)
