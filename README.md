# 🏠 House Price Prediction with Geospatial Machine Learning

## 📌 Overview
This project implements a **machine learning solution to predict rental prices for houses, apartments, and commercial office spaces** using structured property data enriched with **geospatial features** (latitude, longitude, and location-based effects).

The workflow covers **exploratory data analysis (EDA), feature engineering, model training and evaluation**, and deployment through a **Flask REST API** with a simple web interface for real-time predictions.

---

## 🎯 Objectives
- Predict property rental prices (houses, apartments, commercial offices, and shared dorms) with high accuracy  
- Leverage **geolocation data** to capture spatial price patterns  
- Provide a reusable **API endpoint** for real-time model inference  

---

## 📁 Directory structure
```text
.
├── .vscode
│   └── launch.json
├── datasets
│   ├── frequencyTables
│   │   ├── <generated parquet files>
│   ├── preprocessedDatasets
│   │   ├── <generated parquet files>
│   ├── README.md
├── env_setup
│   ├── .DS_Store
│   ├── pycaret311.txt
│   ├── pycaret311.yml
│   ├── tfm-explicit.txt
│   └── tfm-locked.yml
├── Notebooks
│   ├── catboost_info
│   │   ├── <internal files for catboost library>
│   ├── joblib
│   │   ├── mlb_encoders.joblib
│   │   ├── ohe.joblib
│   │   ├── rf.joblib
│   │   └── rf_full_pipeline.joblib
│   ├── web
│   │   └── Form.html
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04.a-GridSearch-GoogleCollab.ipynb
│   ├── 04.b-automl.ipynb
│   ├── 04_model_training.ipynb
│   ├── 05_full_pipeline.ipynb
│   ├── 06_api.ipynb
│   └── logs.log
├── other_files
│   ├── automl.html
│   └── GridSearch.html
├── pickle
│   ├── X_test_final.pkl
│   ├── X_train_final.pkl
│   ├── y_test_final.pkl
│   └── y_train_final.pkl
├── reports
│   └── profile_data.html
├── .gitignore
└── README.md
```

- All the joblib, pkl, parquet, csv, zip files are not included

---

## 📊 Dataset
The original dataset was obtained from the **UCI Machine Learning Repository**:  
https://archive.ics.uci.edu/dataset/555/apartment+for+rent+classified

Two datasets are available:
- ~10,000 instances  
- ~100,000 instances  

The **100K dataset** was used for EDA, preprocessing, modeling, and training due to its higher completeness.
<p align="center">
  <img src="https://github.com/ivanrnarvaez/ApartmentsForRent/blob/main/doc/06.points_map.png" alt="Data points" width="600">
</p>


### Dataset contents
- Property characteristics (size, bedrooms, bathrooms, amenities, etc.)
- Property descriptions and address information
- Price, additional fees, and currency
- Geographic information:
  - Latitude and longitude
  - City, state, and ZIP code

### Preprocessing steps
- Missing value handling
- Outlier detection and treatment
- Feature scaling and encoding
- Implemented pipe line with one-hot encoder and multi-label binarizer for feature engineering in prediction time with new data

### Other datasets used in this project (geographical information):
- Apartment for Rent Classified [Dataset]. (2019). UCI Machine Learning Repository. https://doi.org/10.24432/C5X623.
- ArcGIS. (09/01/2025). Geo-platform. Retrieved from Geo-platform: https://hifld-geoplatform.hub.arcgis.com/datasets/geoplatform::hospitals-1/explore?layer=0&location=38.889162%2C-77.036234%2C11.20
- ArcGIS. (09/01/2025). Geo-platform. Retrieved from Geo-platform: https://hifld-geoplatform.hub.arcgis.com/datasets/87376bdb0cb3490cbda39935626f6604_0/explore?location=38.791132%2C-76.963308%2C10.38
- Census.gov. (09/01/2025). Cartographic Boundary Files. Retrieved from Census.gov: https://www.census.gov/geographies/mapping-files/time-series/geo/cartographic-boundary.html
- Census.gov. (09/01/2025). Census.gov. Retrieved from Cartographic Boundary Files - Shapefile: https://www.census.gov/geographies/mapping-files/time-series/geo/carto-boundary-file.html
- GADM. (09/01/2025). Download GADM data (version 3.6). Retrieved from Download GADM data (version 3.6): https://gadm.org/download_country_v3.html
- OpenDataSoft. (09/01/2025). Data Hub. Retrieved from US Zip Codes Points - United States of America: https://data.opendatasoft.com/explore/dataset/georef-united-states-of-america-zc-point%40public/table/?flg=en-us&sort=zip_code
- Simple Maps. (09/01/2025). United States Cities Database. Retrieved from United States Cities Database: https://simplemaps.com/data/us-cities
- spaCy. (08/01/2025). Hugging Face. Retrieved from Hugging Face: https://huggingface.co/spacy/en_core_web_sm
- Transportation.gov. (09/01/2025). National Transit Map Stops. Retrieved from National Transit Map Stops: https://geodata.bts.gov/datasets/usdot::national-transit-map-stops/explore?location=38.922983%2C-77.035165%2C12.95

<p align="center">
  <img src="https://github.com/ivanrnarvaez/ApartmentsForRent/blob/main/doc/05.cities_map" alt="City map" width="600">
</p>

<p align="center">
  <img src="https://github.com/ivanrnarvaez/ApartmentsForRent/blob/main/doc/07.Zip_city.png" alt="Zip areas" width="600">
</p>

---

## 🔍 Methodology

### 1️⃣ Exploratory Data Analysis (EDA)
Performed using **Jupyter Notebooks**:
- Distribution analysis of numerical and categorical variables
- Correlation analysis
- Spatial visualization of prices
- Outlier identification

---

### 2️⃣ Feature Engineering
- Numerical and categorical feature encoding
- Geospatial features:
  - Distance-based features
  - Neighborhood and spatial lag variables
  - Centroid calculation and spatial influence
- Feature scaling and transformations
- Model ablation analysis

---

### 3️⃣ Model Training
Models evaluated include:

**Baseline (AutoML reference):**
- Random Forest Regressor
- Decision Tree Regressor
- Linear Regression
- Dummy Regressor

**Final selected models:**
- CatBoost Regressor
- Random Forest Regressor
- Ridge Regression

Model selection was based on cross-validation and performance metrics.

---

## 📐 Model Evaluation

### AutoML Baseline Results
| Model                     | MAE      | R²     |
|---------------------------|----------|--------|
| Random Forest Regressor   | 212.66   | 0.7251 |
| Decision Tree Regressor   | 259.40   | 0.5820 |
| Linear Regression         | 330.51   | 0.5416 |
| Dummy Regressor           | 541.47   | -0.0001 |

---

### Final Models (Hyperparameter Tuned)
| Model                    | MAE     | R²    |
|--------------------------|---------|-------|
| CatBoost Regressor       | 207.14  | 0.750 |
| Ridge Regression         | 261.00  | 0.626 |
| Random Forest Regressor  | 202.00  | 0.729 |

---

## 🧠 Tech Stack

### Data Science & Machine Learning
- Python
- Pandas, NumPy
- Scikit-learn
- GeoPandas
- Pickle

### Visualization
- Matplotlib
- Seaborn

### Notebooks
- Jupyter Notebook

### API & Web
- Flask
- REST API
- HTML / CSS (basic frontend)

<p align="center">
  <img src="https://github.com/ivanrnarvaez/ApartmentsForRent/blob/main/doc/01.API_call.png" alt="API call" width="600">
</p>
<p align="center">
  <img src="https://github.com/ivanrnarvaez/ApartmentsForRent/blob/main/doc/02.API_details.png" alt="API details" width="600">
</p>
<p align="center">
  <img src="https://github.com/ivanrnarvaez/ApartmentsForRent/blob/main/doc/03.Payload.png" alt="Client payload" width="600">
</p>
<p align="center">
  <img src="https://github.com/ivanrnarvaez/ApartmentsForRent/blob/main/doc/04.Response.png" alt="API response" width="600">
</p>

---

## 🚀 How to Run the Project

### 1️⃣ Install dependencies
```bash
pip install -r tfm-locked.yml
```

### 2️⃣ Run the Flask API
```bash
python api/app.py
```

#### 3️⃣ Make a prediction

Endpoint
```bash
POST /predict
```

Request payload
```json
{
  "unit_type": "apartment",
  "amenities": ["Pool", "Cable_satellite"],
  "bathrooms_rev": ["1.5"],
  "bedrooms_rev": ["1"],
  "has_photo": "no",
  "pets_allowed": ["cats", "dogs"],
  "source": "RentDigd.com",
  "square_feet": "1234",
  "latitude": "38.924161",
  "longitude": "-77.014160"
}
```

Response
```json
{
  "predictions": 1500
}
```

## 📈 Results & Insights
### Business Perspective

- Location is the most influential factor in rental price prediction
- The number of bathrooms and bedrooms strongly influences customer preferences
- Prediction uncertainty increases in cities or ZIP codes with limited data points
- Spatial dependency between nearby units can be quantified and leveraged
- Allowing pets has minimal impact on price calculation
- Introducing tolerance ranges improves predictive reliability

Technical Perspective

- Random Forest Regressor achieved the lowest prediction error
- CatBoost Regressor showed better variance but slightly higher error

Model size considerations:

| Model                    | Size    | 
|--------------------------|---------|
| CatBoost Regressor       | ~2.6 MB |
| Ridge Regression         | ~104 KB |
| Random Forest Regressor  | ~410 MB |

- Geographic coordinates are the most valuable features, enabling derivation of additional spatial variables
- Spatial weight matrices significantly improved model accuracy
- Regex-based text extraction outperformed pretrained NLP models due to noisy and inconsistent descriptions
- Hyperparameter tuning required several hours, even for simpler models

## ⚠️ Limitations

- Model performance depends on data quality and geographic coverage
- Some cities contain very few data points (2–4), while others have none
- Coastal and port-area locations were excluded due to data inconsistencies
- Market dynamics and temporal effects were not modeled
- Analysis is limited to a single year due to lack of historical data

## 🔮 Future Improvements

- Incorporate time-series and macroeconomic or social indicators
- Add external geospatial data (schools, hospitals, transit, crime, etc.)
- Dockerize and deploy the API to cloud infrastructure
- Enhance frontend visualization and user experience

## 📌 Project Status

✅ Completed

## 👤 Author

Ivan R. Narvaez
> Software Engineer-AI | Data Scientist | Analytics & Digital Transformation
