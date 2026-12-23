# 🏠 Yerevan Rental Price Estimator

### A Machine Learning & Geospatial Analysis Project

Estimating residential rental prices in Yerevan, Armenia, using supervised machine learning, geospatial feature engineering, and statistical anomaly detection.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/16q8aeup89hZnnzZfQmZeYZ8GPFRcXOM5)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://appapppy-5idnczyhduawfcpw5p8rqc.streamlit.app/)

---

[Overview](#overview) • [Dataset](#dataset) • [Methodology](#methodology) • [Models](#models) • [Evaluation](#evaluation) • [Installation](#installation)

---

<a id="overview"></a>

## 📖 Project Overview

Finding a reasonably priced apartment in Yerevan can be challenging because rental prices depend on multiple factors, including location, apartment size, building type, renovation status, and proximity to important city landmarks.

This project develops an end-to-end machine learning pipeline that estimates monthly rental prices in Armenian drams (AMD) and identifies potentially overpriced or suspiciously underpriced properties.

The system combines geospatial feature engineering, regression model benchmarking, statistical anomaly detection, REST API development, and interactive web deployment.

Users can select a property location through an interactive map, enter apartment characteristics, and receive an estimated rental price.

> **Research Question:** Can machine learning accurately estimate residential rental prices in Yerevan using property characteristics and geographical information while identifying unusual pricing patterns?

---

<a id="objectives"></a>

## 🎯 Project Objectives

- Develop an automated rental housing data processing pipeline.
- Analyze relationships between property characteristics and rental prices.
- Investigate the influence of geographical location on rental prices.
- Engineer geographical distance features using important Yerevan landmarks.
- Train and compare four supervised regression algorithms.
- Evaluate model performance using 5-fold cross-validation.
- Identify potentially overpriced and underpriced rental properties.
- Develop a REST API for real-time rental price predictions.
- Deploy an interactive and publicly accessible Streamlit web application.

---

## 📑 Table of Contents

- [Project Overview](#overview)
- [Project Objectives](#objectives)
- [Dataset](#dataset)
- [Technology Stack](#stack)
- [Methodology](#methodology)
- [Exploratory Data Analysis](#eda)
- [Statistical Analysis](#statistics)
- [Feature Engineering](#features)
- [Machine Learning Models](#models)
- [Model Selection & Threshold Optimization](#selection)
- [Model Evaluation](#evaluation)
- [Anomaly Detection](#anomaly)
- [Project Outputs](#outputs)
- [Business Applications](#applications)
- [Project Structure](#structure)
- [Getting Started](#installation)
- [Reproducibility](#reproducibility)
- [Limitations and Future Work](#future)
- [References](#references)

---

<a id="dataset"></a>

## 📊 Dataset

The project uses a structured dataset representing residential rental properties across Yerevan, Armenia.

The default data generation pipeline creates synthetic rental listings containing geographical coordinates, apartment characteristics, building information, and monthly rental prices.

| Attribute | Description |
|---|---|
| Total observations | 1,500 rental listings |
| Input features | 12 features before encoding |
| Numerical features | 11 |
| Categorical features | 1 |
| Problem type | Supervised Regression |
| Target variable | `price_amd` |
| Currency | Armenian Dram (AMD) |
| Geographic coverage | Yerevan, Armenia |
| Training dataset | 1,200 observations (80%) |
| Testing dataset | 300 observations (20%) |
| Database | SQLite |

### Dataset Features

| Feature | Description | Type |
|---|---|---|
| `latitude` | Property latitude | Numerical |
| `longitude` | Property longitude | Numerical |
| `area_sqm` | Apartment area in square meters | Numerical |
| `rooms` | Number of rooms | Numerical |
| `floor` | Apartment floor | Numerical |
| `total_floors` | Total number of building floors | Numerical |
| `is_renovated` | Renovation status | Binary |
| `building_type` | Type of residential building | Categorical |
| `dist_city_center_km` | Distance to Republic Square | Numerical |
| `dist_metro_barekamutyun_km` | Distance to Barekamutyun Metro | Numerical |
| `dist_university_ysu_km` | Distance to Yerevan State University | Numerical |
| `dist_cascade_complex_km` | Distance to Cascade Complex | Numerical |
| `price_amd` | Monthly rental price | Target |

### Data Generation and Storage

The data processing pipeline consists of three main components.

1. **Data Generation** — `generate_data.py` generates synthetic rental listings.
2. **Data Ingestion** — `scraper_cron.py` processes and stores listings in a SQLite database.
3. **Data Extraction** — `train_model.py` retrieves active listings from the database for model training.

The pipeline also introduces eight artificial pricing anomalies to demonstrate the anomaly detection system.

> The current dataset is synthetic. Model performance on real-world rental listings requires further validation.

---

<a id="stack"></a>

## 🛠 Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation and preprocessing |
| NumPy | Numerical computations |
| Scikit-learn | Machine learning and model evaluation |
| GeoPy | Geographical distance calculations |
| SQLite | Database management |
| FastAPI | REST API development |
| Uvicorn | API server |
| Streamlit | Interactive web application |
| Joblib | Model serialization |
| Pytest | Automated testing |
| Google Colab | Machine learning experimentation |
| GitHub | Version control and project management |

---

<a id="methodology"></a>

## 🔬 Methodology

The project follows an end-to-end machine learning workflow.

```mermaid
flowchart TD
    A[Data Generation] --> B[SQLite Database]
    B --> C[Data Preprocessing]
    C --> D[Exploratory Data Analysis]
    D --> E[Geospatial Feature Engineering]
    E --> F[Train-Test Split]
    F --> G[5-Fold Cross-Validation]
    G --> H[Model Comparison]
    H --> I[Best Model Selection]
    I --> J[Model Evaluation]
    J --> K[Anomaly Detection]
    K --> L[FastAPI]
    K --> M[Streamlit Application]
```

### 1. Data Preprocessing

- Extraction of active rental listings.
- Selection of relevant input features.
- Numerical feature standardization.
- Categorical feature encoding.
- Logarithmic transformation of rental prices.

### 2. Train-Test Split

The dataset is divided into two independent subsets.

| Dataset | Percentage | Observations |
|---|---:|---:|
| Training Set | 80% | 1,200 |
| Testing Set | 20% | 300 |
| Total | 100% | 1,500 |

A fixed random state of `42` is used to ensure reproducibility.

### 3. Machine Learning Pipeline

The preprocessing and regression models are combined using Scikit-learn pipelines.

- `StandardScaler` for numerical features.
- `OneHotEncoder` for categorical features.
- `ColumnTransformer` for feature-specific transformations.
- `Pipeline` for consistent preprocessing and model training.

All preprocessing transformations are fitted within the training folds to prevent data leakage.

---

<a id="eda"></a>

## 📈 Exploratory Data Analysis

Exploratory Data Analysis (EDA) helps investigate the structure of the rental housing dataset and understand potential relationships between property characteristics and rental prices.

The main areas of interest include:

- Distribution of monthly rental prices.
- Rental price differences across Yerevan districts.
- Relationship between apartment area and rental price.
- Influence of the number of rooms.
- Impact of renovation status.
- Relationship between location and rental price.
- Identification of unusual rental prices.
- Geographical distribution of properties.

### Key Analytical Questions

- Are larger apartments generally more expensive?
- How does distance from the city center influence rental prices?
- Do renovated apartments have higher estimated rental values?
- How much does building type influence rental prices?
- Which properties have unusually high or low asking prices?

📓 [Explore the Google Colab Notebook](https://colab.research.google.com/drive/16q8aeup89hZnnzZfQmZeYZ8GPFRcXOM5)

---

<a id="statistics"></a>

## 📐 Statistical Analysis

### Logarithmic Target Transformation

Rental prices are transformed using the natural logarithm before model training.

$$
y_{log} = \ln(price_{AMD})
$$

This transformation aims to:

- Reduce the influence of extremely expensive properties.
- Improve the stability of regression models.
- Capture proportional differences in rental prices.
- Reduce the effect of right-skewed price distributions.

After prediction, the estimated logarithmic price is converted back into AMD.

$$
\hat{y}_{AMD} = e^{\hat{y}_{log}}
$$

### Residual Analysis

Residuals represent the difference between actual and predicted logarithmic rental prices.

$$
e_i = y_i - \hat{y}_i
$$

The standard deviation of logarithmic residuals is used to construct the anomaly detection boundaries.

$$
\sigma_{log} = 0.1001
$$

---

<a id="features"></a>

## 📍 Feature Engineering

One of the main components of this project is geographical feature engineering.

Using property latitude and longitude, the system calculates geographical distances between rental properties and four important locations in Yerevan.

### Geographical Reference Points

| Landmark | Latitude | Longitude |
|---|---:|---:|
| Republic Square | 40.1777 | 44.5126 |
| Barekamutyun Metro Station | 40.1983 | 44.4904 |
| Yerevan State University | 40.1818 | 44.5262 |
| Cascade Complex | 40.1912 | 44.5155 |

### Engineered Features

- `dist_city_center_km`
- `dist_metro_barekamutyun_km`
- `dist_university_ysu_km`
- `dist_cascade_complex_km`

Geographical distances are calculated using the `geodesic` function from the GeoPy library.

```python
from geopy.distance import geodesic

distance = geodesic(
    (latitude, longitude),
    (40.1777, 44.5126)
).kilometers
```

These features allow machine learning models to capture location-related pricing patterns beyond raw geographical coordinates.

### Feature Categories

| Category | Features |
|---|---|
| Geographical | Latitude, longitude |
| Physical | Apartment area, rooms, floor |
| Building | Building type, total floors |
| Condition | Renovation status |
| Accessibility | Distances to four landmarks |

---

<a id="models"></a>

## 🤖 Machine Learning Models

Four supervised regression algorithms were trained and compared using 5-fold cross-validation.

### 1. Ridge Regression

A linear regression model with L2 regularization used as a baseline for comparing more complex machine learning algorithms.

### 2. Random Forest Regressor

An ensemble learning algorithm that combines multiple decision trees to capture nonlinear relationships between rental property characteristics and prices.

### 3. Gradient Boosting Regressor

An ensemble algorithm that sequentially builds decision trees, with each new tree attempting to reduce the prediction errors of previous trees.

### 4. Histogram-Based Gradient Boosting

A computationally efficient implementation of Gradient Boosting that groups continuous feature values into discrete bins.

### Model Comparison

The following results were obtained using 5-fold cross-validation on logarithmically transformed rental prices.

| Model | CV Log-MAE ↓ | CV Log-RMSE ↓ | CV R² ↑ |
|---|---:|---:|---:|
| Ridge Regression | 0.0938 | 0.1215 | 0.9406 |
| Random Forest | 0.0906 | 0.1195 | 0.9426 |
| **Gradient Boosting** | **0.0756** | **0.0992** | **0.9602** |
| Histogram Gradient Boosting | 0.0765 | 0.1027 | 0.9574 |

### 🏆 Selected Model — Gradient Boosting Regressor

Gradient Boosting achieved the lowest cross-validation MAE and RMSE, along with the highest cross-validation R² score.

It was selected as the final regression model for rental price estimation.

---

<a id="selection"></a>

## ⚙️ Model Selection & Threshold Optimization

### Cross-Validation

A 5-fold cross-validation strategy was applied to evaluate model performance across different subsets of the training dataset.

The training dataset was divided into five folds.

- Four folds were used for training.
- One fold was used for validation.
- The process was repeated five times.
- The average performance was calculated for each model.

### Model Selection Criteria

The primary selection metric was the Mean Absolute Error calculated in logarithmic price space.

$$
MAE = \frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|
$$

The model with the lowest average cross-validation MAE was selected.

The current implementation compares predefined model configurations.

### Anomaly Detection Threshold

A statistical threshold of ±2 standard deviations is applied to logarithmic prediction residuals.

| Parameter | Value |
|---|---:|
| Cross-validation folds | 5 |
| Random state | 42 |
| Test size | 20% |
| Residual standard deviation | 0.1001 |
| Anomaly threshold | ±2σ |
| Selected model | Gradient Boosting |

---

<a id="evaluation"></a>

## 📊 Model Evaluation

The selected Gradient Boosting model was evaluated on an independent test dataset containing 300 synthetic rental properties.

Predictions were converted back into Armenian drams before calculating the final evaluation metrics.

### Final Model Performance

| Evaluation Metric | Result |
|---|---:|
| **Mean Absolute Error (MAE)** | **48,571.52 AMD** |
| **Root Mean Squared Error (RMSE)** | **68,071.30 AMD** |
| **R² Score** | **0.9522** |
| **Explained Variance (R²)** | **95.22%** |
| **Log Residual Standard Deviation** | **0.1001** |

### Mean Absolute Error (MAE)

$$
MAE = \frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|
$$

On average, the predicted rental price differs from the generated rental price by approximately 48,572 AMD.

### Root Mean Squared Error (RMSE)

$$
RMSE = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
$$

RMSE gives greater importance to large prediction errors.

### Coefficient of Determination (R²)

$$
R^2 = 1-\frac{\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}{\sum_{i=1}^{n}(y_i-\bar{y})^2}
$$

The final model explains approximately **95.22% of the variation in rental prices within the synthetic test dataset**.

---

<a id="anomaly"></a>

## 🚨 Anomaly Detection

In addition to rental price estimation, the application identifies properties with unusual asking prices.

The anomaly detection system uses the standard deviation of logarithmic prediction residuals.

### Lower Price Boundary

$$
Lower = e^{\hat{y}_{log}-2\sigma}
$$

### Upper Price Boundary

$$
Upper = e^{\hat{y}_{log}+2\sigma}
$$

### Property Classification

| Condition | Classification |
|---|---|
| Asking Price < Lower Boundary | 🔴 Suspiciously Underpriced |
| Lower Boundary ≤ Asking Price ≤ Upper Boundary | 🟢 Within Expected Range |
| Asking Price > Upper Boundary | 🟠 Potentially Overpriced |

### Example Prediction

Assume that the machine learning model estimates a monthly rental price of **300,000 AMD**.

| Attribute | Value |
|---|---:|
| Estimated Fair Price | 300,000 AMD |
| Lower Boundary | ≈ 245,600 AMD |
| Upper Boundary | ≈ 366,500 AMD |

| Listed Price | Result |
|---|---|
| 220,000 AMD | 🔴 Suspiciously Underpriced |
| 320,000 AMD | 🟢 Within Expected Range |
| 390,000 AMD | 🟠 Potentially Overpriced |

The system provides an additional decision-support mechanism for users searching for rental properties.

> An anomaly alert indicates that a listing requires further investigation. It does not establish fraudulent activity.

---

<a id="outputs"></a>

## 📦 Project Outputs

The project produces several reusable machine learning and application components.

| Output | Description |
|---|---|
| `listings_dataset.csv` | Rental property dataset |
| `listings.db` | SQLite database |
| `fair_price_model.joblib` | Trained machine learning pipeline |
| `model_metadata.json` | Model evaluation results and parameters |
| `app.py` | FastAPI backend |
| `streamlit_app.py` | Interactive web application |
| `features.py` | Geospatial feature engineering |
| `train_model.py` | Model training and evaluation pipeline |

### Interactive Web Application

The Streamlit application allows users to:

- Select property locations through an interactive map.
- Enter apartment area.
- Specify the number of rooms.
- Select building characteristics.
- Specify renovation status.
- Enter the property's asking price.
- Generate rental price predictions.
- Identify potentially unusual rental prices.

### 🌐 Live Application

[Launch Rental Price Estimator](https://appapppy-5idnczyhduawfcpw5p8rqc.streamlit.app/)

### 📓 Google Colab Notebook

[Open Machine Learning Notebook](https://colab.research.google.com/drive/16q8aeup89hZnnzZfQmZeYZ8GPFRcXOM5)

---

<a id="applications"></a>

## 💼 Business Applications

### 🏠 Tenants

- Compare rental prices.
- Identify potentially overpriced apartments.
- Make more informed rental decisions.
- Investigate suspiciously inexpensive listings.

### 🏢 Property Owners

- Explore estimated rental values.
- Understand the influence of property characteristics.
- Compare different property configurations.

### 📈 Real Estate Agencies

- Support automated property valuation.
- Analyze geographical pricing patterns.
- Assist agents with rental price comparisons.

### 🛡 Rental Platforms

- Identify unusual property listings.
- Prioritize listings for manual review.
- Improve rental market transparency.

---

<a id="structure"></a>

## 📂 Project Structure

```text
Rental-Price-Estimator/
│
├── .github/
│   └── workflows/
│
├── .devcontainer/
│
├── notebooks/
│   └── 01_eda_and_modeling.ipynb
│
├── tests/
│   └── test_api.py
│
├── app.py
├── features.py
├── generate_data.py
├── listings_dataset.csv
├── model_metadata.json
├── ontology.py
├── pyproject.toml
├── requirements.txt
├── scraper_cron.py
├── streamlit_app.py
├── train_model.py
├── .gitignore
└── README.md
```

---

<a id="installation"></a>

## 🚀 Getting Started

### Prerequisites

- Python
- pip
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/arrmmirr/Rental-Price-Estimator.git
```

### 2. Navigate to the Project Directory

```bash
cd Rental-Price-Estimator
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

#### Windows PowerShell

```powershell
.venv\Scripts\Activate.ps1
```

#### Linux / macOS

```bash
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Generate and Store Rental Listings

```bash
python scraper_cron.py
```

### 6. Train the Machine Learning Model

```bash
python train_model.py
```

### 7. Run Automated Tests

```bash
python -m pytest -v
```

### 8. Start the FastAPI Server

```bash
uvicorn app:app --reload
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

### 9. Launch the Streamlit Application

Open a second terminal, activate the virtual environment, and run:

```bash
streamlit run streamlit_app.py
```

The application will be available at:

```text
http://localhost:8501
```

---

## 🔌 API Endpoints

| Endpoint | Description |
|---|---|
| `/health` | API health check |
| `/api/v1/model-info` | Retrieve model information |
| `/api/v1/valuation` | Generate rental price estimation |
| `/docs` | Interactive API documentation |

---

<a id="reproducibility"></a>

## 🔁 Reproducibility

The project includes several mechanisms to support reproducible machine learning experiments.

- Fixed random seed (`random_state=42`).
- Consistent train-test split.
- Five-fold cross-validation.
- Standardized preprocessing pipelines.
- Centralized feature engineering.
- Automated model serialization.
- Stored model evaluation metrics.
- Dependency management through `requirements.txt`.
- Automated API testing.

The model evaluation results are stored in:

```text
model_metadata.json
```

---

<a id="future"></a>

## 🔮 Limitations and Future Work

### Current Limitations

- The current training dataset contains synthetic rental listings.
- Geographic coverage is limited to Yerevan.
- The model does not account for all possible apartment amenities.
- Seasonal rental price fluctuations are not explicitly modeled.
- Geographical distances do not represent actual travel times.
- Statistical anomaly detection cannot independently confirm fraud.
- Real-world predictive performance remains unverified.

### Future Improvements

- Integrate real-world rental listings from authorized data sources.
- Expand the dataset to other Armenian cities.
- Implement automated hyperparameter tuning using GridSearchCV or RandomizedSearchCV.
- Experiment with XGBoost, LightGBM, and CatBoost.
- Introduce SHAP-based model explainability.
- Include additional geographical features such as schools, hospitals, parks, and shopping centers.
- Incorporate seasonal rental market trends.
- Implement automated model retraining.
- Improve anomaly detection using Isolation Forest.
- Develop historical rental price forecasting.
- Validate model performance using real-world rental transactions.

---

<a id="references"></a>

## 📚 References

- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [Pandas Documentation](https://pandas.pydata.org/docs/)
- [NumPy Documentation](https://numpy.org/doc/)
- [GeoPy Documentation](https://geopy.readthedocs.io/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [SQLite Documentation](https://www.sqlite.org/docs.html)
- [Google Colab Notebook](https://colab.research.google.com/drive/16q8aeup89hZnnzZfQmZeYZ8GPFRcXOM5)

---

## 🔗 Project Links

| Resource | Link |
|---|---|
| GitHub Repository | [View Repository](https://github.com/arrmmirr/Rental-Price-Estimator) |
| Live Web Application | [Launch Application](https://appapppy-5idnczyhduawfcpw5p8rqc.streamlit.app/) |
| Google Colab | [Open Notebook](https://colab.research.google.com/drive/16q8aeup89hZnnzZfQmZeYZ8GPFRcXOM5) |

---

<div align="center">

### 🏠 Yerevan Rental Price Estimator

**Machine Learning • Geospatial Analysis • Anomaly Detection • Web Deployment**

⭐ If you find this project interesting, consider giving the repository a star!

</div>
