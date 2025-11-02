# CS5228-2510 Final Project: HDB Resale PricePrediction  

**National University of Singapore — School of Computing**

---

## 👥 Authors  

Team 5 - Goose goose duck

| Name | Email | Affiliation |
|------|--------|-------------|
| **E Ertai** | ertai.e@u.nus.edu | NUS School of Computing |
| **Hou Pengkun** | houpengkun@u.nus.edu | NUS School of Computing |
| **Lyu Qiuyuan** | qiuyuan@u.nus.edu | NUS School of Computing |
| **Tong Fanghui** | e1344642@u.nus.edu | NUS School of Computing |
| **Wang Yian** | e1538654@u.nus.edu | NUS School of Computing |

---

## 🏠 Project Overview  

This project develops a comprehensive **machine learning pipeline** for predicting HDB resale flat prices in Singapore (2017–2025).  
It integrates **geospatial, temporal, and categorical** feature representations into a unified modeling and evaluation framework.

Key contributions include:
- **Comprehensive Feature Engineering** — combining geocoded coordinates, POI-based accessibility (distance & density metrics), and yearly lag features capturing temporal dynamics.  
- **Data-Driven Category Consolidation** — merging rare categorical values using multi-metric statistical similarity tests to reduce overfitting.  
- **Comparative Model Evaluation** — benchmarking CatBoost, MLP, and TabTransformer under identical configurations.  
- **Encoding Strategy & Target Transformation Analysis** — studying one-hot, ordinal, and target encodings with normalization/log transformations.  
- **Interpretability & Parameter Efficiency** — using SHAP to explain predictions and comparing model efficiency across architectures.

CatBoost achieves the best overall performance (RMSE = **24,645**, MAPE = **3.53%**), while TabTransformer demonstrates strong parameter efficiency, achieving competitive accuracy with only **25%** of MLP parameters.

---

## 📁 Repository Structure  

```
5228PROJECT_OFFICAL/
│
├── data/ # Original HDB resale and auxiliary POI datasets
│   ├── train.csv, test.csv # Original training and test datasets
│   ├── train_data_eda.csv, test_data_eda.csv # Processed datasets after EDA
│   ├── sg-*-.csv # Auxiliary POI datasets (hawkers, MRT stations, schools, shopping malls)
│
├── eda.ipynb # Exploratory Data Analysis notebook
│   - Analyzes target variable distribution (resale_price)
│   - Explores categorical and numerical features
│   - Identifies data quality issues (missing values, inconsistencies)
│   - Performs feature standardization (FLAT_TYPE normalization, lowercase conversion)
│   - Visualizes relationships between features and target (boxplots, scatter plots)
│   - Saves cleaned datasets for further processing
│
├── geo_code/ # Geocoding & Point-of-Interest (POI) feature extraction
│   ├── geocoding.py # Geocoding script
│   │   - Converts HDB addresses (block + street) to lat/lng coordinates
│   │   - Uses Google Maps Geocoding API with caching mechanism
│   │   - Handles address normalization and abbreviation mapping
│   │   - Outputs train_with_loc.csv and test_with_loc.csv
│   │
│   ├── poi.ipynb # POI feature extraction notebook
│   │   - Calculates POI density and nearest distance features
│   │   - Uses Haversine distance with BallTree for efficient computation
│   │   - Computes features for multiple radius (500m, 1000m, 1500m)
│   │   - POI types: hawkers, MRT stations, primary/secondary schools, shopping malls
│   │   - Outputs train_loc_poi.csv and test_loc_poi.csv
│   │
│   ├── singapore_map_visualization.ipynb # Geospatial visualization notebook
│   │   - Visualizes HDB locations on Singapore map
│   │   - Creates heatmaps and scatter plots of property distributions
│   │   - Generates high-resolution PDF maps for analysis
│   │
│   └── geocode_cache.json # Caching file for geocoding API calls
│
├── lag/ # Construction of yearly lag features capturing temporal price trends
│   ├── annual_lag.ipynb # Temporal lag feature construction notebook
│   │   - Combines historical HDB resale data (2012-2016) with current dataset
│   │   - Analyzes price trends by year, month, and year-month combinations
│   │   - Constructs town-year level lag features (mean price, count, etc.)
│   │   - Applies lag mapping to train/test datasets while preventing data leakage
│   │   - Outputs train_loc_poi_lag.csv and test_loc_poi_lag.csv
│   │   - Generates year_town_lag.json mapping dictionary
│   │
│   └── ResaleFlatPrices*.csv # Historical HDB resale data (2012-2016)
│
├── merge/ # Similarity-based merging of rare categorical values
│   ├── category_merge.ipynb # Category merging notebook
│   │   - Analyzes rare categorical values (flat_model, flat_type, POI features)
│   │   - Applies statistical tests (Mahalanobis, KS, Mann-Whitney U) for similarity
│   │   - Merges statistically similar rare categories to reduce overfitting
│   │   - Generates correlation matrices and feature importance analysis
│   │   - Outputs train_loc_poi_lag_merged.csv and test_loc_poi_lag_merged.csv
│   │
│   ├── visual.ipynb # Visualization notebook for merged categories
│   │   - Creates joy plots for price distributions of merged categories
│   │   - Visualizes price distributions before/after merging (e.g., maisonette variants)
│   │   - Generates correlation heatmaps for top features
│   │
│   └── *.pdf # Visualization outputs (heatmaps, distributions)
│
├── experiment/ # Training scripts for CatBoost, MLP, and TabTransformer
│   ├── train_resale_catboost.py # CatBoost model training script
│   │   - Implements CatBoost regressor with built-in categorical encoding
│   │   - Supports feature selection (all features vs. selected features)
│   │   - Tracks training curves (RMSE, MAPE) with visualization
│   │   - Saves best model, preprocessor, and metadata
│   │   - Generates test predictions and training curves PDF
│   │
│   ├── train_resale_mlp_encoding.py # Multi-Layer Perceptron training script
│   │   - Implements MLP with PyTorch
│   │   - Supports multiple encoding strategies (one-hot, ordinal, target encoding)
│   │   - Supports target transformations (log, normalization, original)
│   │   - Configurable architecture (hidden layers, dropout, learning rate)
│   │   - Saves best model checkpoints and training history
│   │
│   ├── train_resale_tabtransformer.py # TabTransformer model training script
│   │   - Implements TabTransformer architecture using tab_transformer_pytorch
│   │   - Uses ordinal encoding + embedding layers for categorical features
│   │   - Configurable attention heads, encoder depth, embedding dimensions
│   │   - Tracks training curves and model performance
│   │
│   └── [experiment folders]/ # Model outputs organized by timestamp
│       └── Contains: best_model.*, metadata.json, training_curves.pdf, test_predictions.csv
│
├── explainability/ # SHAP-based interpretability analysis and visualization
│   ├── SHAP.ipynb # SHAP interpretability analysis notebook
│   │   - Trains CatBoost model on final merged dataset
│   │   - Computes SHAP values for feature importance
│   │   - Generates SHAP summary plots, force plots, and feature importance plots
│   │   - Analyzes spatial patterns (latitude/longitude impact on price)
│   │   - Identifies top predictive features (floor area, flat model, lease year)
│   │
│   └── *.pdf # SHAP visualization outputs (summary plots, force plots, feature importance)
│
├── para/ # Model parameter counts and result comparison tables
│   └── experiments_results.xlsx # Summary of all experiment results and model comparisons
│
└── README.md # Project documentation (this file)
```
---

## ⚙️ Implementation Details  

- **Feature Engineering:**  
  Incorporates coordinate-based distance metrics, POI densities, and yearly lag features at the town-year level.  
  Prevents data leakage via strict temporal partitioning.

- **Category Merging:**  
  Applies Mahalanobis, KS, and Mann–Whitney U tests to merge statistically similar rare categories.

- **Model Training:**  
  - CatBoost with 12,000 estimators (depth=8, lr=0.02)  
  - MLP with 4 layers (64–128 units, dropout=0.1, lr=0.002)  
  - TabTransformer with variable embedding size (8–16), encoder depth (1–3), and 2–4 attention heads  

- **Evaluation Metrics:**  
  Root Mean Squared Error (RMSE), Mean Absolute Error (MAE), Mean Absolute Percentage Error (MAPE)

---

## 📊 Key Results  

| Model | Feature Config | Encoding | MAPE (%) | RMSE | Parameters |
|--------|----------------|-----------|-----------|--------|-------------|
| CatBoost | All (7+31) | Target (built-in) | **3.53** | **24,645** | – |
| TabTransformer | All (7+31) | Ordinal + Embedding | 3.74 | 26,279 | 310,791 |
| MLP | All (7+31) | One-Hot | 3.86 | 27,173 | 530,753 |

---

## 🔍 Explainability  

We apply **SHAP (SHapley Additive exPlanations)** to quantify the contribution of each feature:  
- **Top predictors:** floor area, flat model, and lease commence year  
- **Spatial pattern:** lower latitude & higher longitude correspond to high-value regions (e.g., Marina Bay area)

---
