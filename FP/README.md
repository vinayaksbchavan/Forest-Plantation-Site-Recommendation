# Forest Plantation ML System - FastAPI Web Application

A production-ready web application for forest plantation site analysis using machine learning. This system provides an intuitive UI for uploading data, training ML models, performing data analysis, generating site maps, and checking performance metrics.

## Features

- 📤 **File Upload**: Upload CSV files with forest plantation data (latitude, longitude, and various environmental features)
- 🧠 **Model Training**: Train XGBoost models for site suitability prediction
- 📊 **Data Analysis**: Interactive visualizations using Plotly
- 🗺️ **Site Mapping**: Interactive maps using Folium showing site locations with suitability information
- 📈 **Performance Check**: Comprehensive performance metrics and benchmarks
- 💾 **Results Download**: Export analysis results as CSV

## Installation

1. **Install Python dependencies:**
```bash
pip install -r requirements.txt
```

## Running the Application

1. **Start the FastAPI server:**
```bash
python main.py
```

Or using uvicorn directly:
```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

2. **Open your browser and navigate to:**
```
http://localhost:8000
```

## Usage

1. **Upload Data**: Click "Browse Files" or drag and drop a CSV file containing forest plantation data
   - Required columns: `latitude`, `longitude`
   - Optional columns: `elevation`, `slope`, `soil_depth`, `organic_carbon`, `village_distance_km`, `open_forest_pct`, `moderate_dense_forest_pct`, `very_dense_forest_pct`, `non_forest_pct`, `aspect`, `ph_level`, `population_density`, `road_density`, `temperature`, `precipitation`, `forest_change_2015_2019`, `tree_cover_loss`

2. **Train Model**: Click "Train Model" to train the ML model on your data

3. **Data Analysis**: Click "Data Analysis" to generate interactive visualizations and statistics

4. **Site Mapping**: Click "Site Mapping" to view an interactive map with site locations

5. **Performance Check**: Click "Performance Check" to view model performance metrics

6. **Download Results**: Click "Download Results" to export analysis results as CSV

## Project Structure

```
FP/
├── main.py                      # FastAPI application
├── plantation_system.py         # ML system (existing)
├── forest_plantation_realistic_5000.csv  # Sample data
├── requirements.txt             # Python dependencies
├── templates/
│   └── index.html              # Frontend UI
├── static/                      # Static files (maps, etc.)
├── uploads/                     # Uploaded files
└── models/                      # Trained models
```

## API Endpoints

- `GET /` - Main UI
- `POST /api/upload` - Upload CSV file
- `POST /api/train` - Train ML model
- `GET /api/training-status` - Get training status
- `POST /api/analyze` - Perform data analysis
- `POST /api/map` - Generate site map
- `GET /api/performance` - Get performance metrics
- `GET /api/download-results` - Download results CSV

## Technologies Used

- **Backend**: FastAPI, Python
- **Frontend**: HTML5, CSS3, JavaScript, Bootstrap 5
- **ML**: XGBoost, scikit-learn
- **Visualization**: Plotly, Folium
- **Data Processing**: Pandas, NumPy

## Notes

- The application automatically creates necessary directories on startup
- Models are saved in the `models/` directory
- Uploaded files are stored in the `uploads/` directory
- The system handles missing columns gracefully by creating synthetic targets when needed
