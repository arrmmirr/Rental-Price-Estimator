🏠 Yerevan Rental Price Estimator
A Machine Learning & Geospatial Analysis Project
Estimate monthly rent in Armenian drams (AMD) and check whether an asking price looks unusually high or low for a Yerevan apartment.
![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg) ![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)
---
Overview • Dataset • Methodology • Models • Evaluation • Installation
> **Data note** — The default workflow generates 1,500 synthetic listings. The scores below measure performance on simulated data. Real-world accuracy remains untested.
---
<a id="overview"></a>
📖 Project Overview
How much should a renovated two-room apartment near Barekamutyun Metro cost? What if the same apartment were closer to Republic Square?
The Streamlit app lets you select a location on a map, enter apartment details and compare an asking price with the model’s estimate. A FastAPI service makes the same type of valuation available to other applications.
> **Research question** — How accurately can a regression model estimate monthly rent from apartment details and location, and which asking prices fall outside its usual error range?
---
<a id="objectives"></a>
🎯 Project Objectives
Combine apartment characteristics with distances to four Yerevan landmarks.
Compare four regression models using the same five validation folds.
Report prediction errors in AMD so readers can judge their practical size.
Flag unusually priced listings for further review.
---
<a id="contents"></a>
📑 Table of Contents
Project Overview
Project Objectives
Dataset
Technology Stack
Methodology
Exploratory Data Analysis
Statistical Analysis
Feature Engineering
Machine Learning Models
Model Selection & Alert Thresholds
Model Evaluation
Interpreting a Valuation
Project Outputs
Business Applications
Getting Started
Reproducibility
Limitations and Future Work
References
---
<a id="dataset"></a>
📊 Dataset
Attribute	Description
Coverage	Residential rentals in Yerevan, Armenia
Source	Synthetic listings from generate_data.py
Storage	Active rows in the SQLite table `web_listings`
Observations	1,500 in the recorded training run
Inputs	11 numeric features and one categorical feature before encoding
Target	Monthly rent in AMD, stored as `price_amd`
Task	Supervised regression
Split	1,200 training rows and 300 held-out rows
Data collection
Despite its name, scraper_cron.py calls a mock listing generator. It raises four rents by 45% and lowers four by 45% to demonstrate the review process. The training script reads from `listings.db` directly.
---
<a id="stack"></a>
🛠 Technology Stack
Technology	Purpose
Python, pandas, NumPy	Prepare listings and transform prices
SQLite	Store listings and review records
GeoPy	Compute distances from property coordinates
Scikit-learn	Preprocess features, compare models and evaluate predictions
Joblib	Save the fitted pipeline
FastAPI, Uvicorn	Serve valuation requests
Streamlit	Provide an interactive map and price comparison
Pytest	Test the API
---
<a id="methodology"></a>
🔬 Methodology
Load active listings and calculate distances to the four landmarks.
Take the natural logarithm of monthly rent and reserve 20% of rows for testing.
Within each training fold, standardize numeric inputs and one-hot encode building type.
Select the model with the lowest average validation error in log rent.
Refit the selected pipeline on the training data and convert predictions back to AMD for testing.
---
<a id="eda"></a>
📈 Exploratory Data Analysis
The project notebook covers district visualizations and model comparisons. When comparing districts, check whether apartment sizes differ across them. A district with larger apartments can have a higher median rent even when rent per square meter is similar.
---
<a id="statistics"></a>
📐 Statistical Analysis
The model works in log space so that proportional differences matter. For example, a change from 200,000 to 220,000 AMD has the same log difference as a change from 400,000 to 440,000 AMD. Both increases are 10%.
---
<a id="features"></a>
📍 Feature Engineering
features.py defines the inputs shared by the training and valuation workflows.
Group	Inputs
Location	Latitude and longitude
Apartment	Area in m², room count, floor and renovation status
Building	Total floors and building type
Distance in km	Republic Square, Barekamutyun Metro, Yerevan State University and the Cascade Complex
The distances measure the shortest path along the Earth’s surface. Walking routes and travel times may differ.
---
<a id="models"></a>
🤖 Machine Learning Models
Five-fold cross-validation on the training set produced the following results from model_metadata.json. All three columns use log rent.
Model	MAE ↓	RMSE ↓	R² ↑
Ridge Regression	0.0938	0.1215	0.9406
Random Forest	0.0906	0.1195	0.9426
Gradient Boosting	0.0756	0.0992	0.9602
Histogram Gradient Boosting	0.0765	0.1027	0.9574
---
<a id="selection"></a>
⚙️ Model Selection & Alert Thresholds
train_model.py compares four preset model configurations. Gradient Boosting won by a small margin over Histogram Gradient Boosting on the selection metric, mean absolute error in log rent.
The alert rule uses the standard deviation of log residuals, σ = 0.1001. For a predicted monthly rent of P, the review range runs from P × exp(−2σ) to P × exp(2σ).
---
<a id="evaluation"></a>
📊 Model Evaluation
The saved model achieved the following results on 300 held-out synthetic listings after converting estimates back to AMD.
Metric	Result	Interpretation
MAE	48,571.52 AMD	Average absolute difference between estimated and generated rent
RMSE	68,071.30 AMD	Gives more weight to larger errors
R²	0.9522	The model explained about 95.2% of rent variation in this test set
---
<a id="explainability"></a>
🔎 Interpreting a Valuation
For an estimated rent of 300,000 AMD, the review range is approximately 245,600–366,500 AMD.
Asking price	Interpretation
220,000 AMD	Below the range. Check the listing details and rental terms.
320,000 AMD	Inside the range. Compare with similar nearby apartments.
390,000 AMD	Above the range. Check whether amenities or included expenses explain the difference.
A flag alone cannot establish fraud. The range is a rule of thumb, and its coverage on real listings is unknown.
---
<a id="outputs"></a>
📦 Project Outputs
File	Purpose
`listings.db`	Local SQLite database created during ingestion
`fair_price_model.joblib`	Trained pipeline and valuation parameters
model_metadata.json	Selected model, benchmark scores and residual spread
app.py	API for health checks, model information and valuations
streamlit_app.py	Interactive rental estimator
---
<a id="applications"></a>
💼 Business Applications
Renters can compare an asking price with an estimate for a similar apartment.
Property owners can explore how the estimate changes with location or renovation status.
Listing platforms can prototype a review queue for unusual prices.
---
<a id="installation"></a>
🚀 Getting Started
Try it online
Launch the Streamlit app • Open the Google Colab notebook
Run locally
Clone the repository and create a Python virtual environment.
```bash
git clone https://github.com/arrmmirr/Rental-Price-Estimator.git
cd Rental-Price-Estimator
python -m venv .venv
```
Activate it with `source .venv/bin/activate` on macOS or Linux, or `.venv\Scripts\Activate.ps1` in Windows PowerShell.
Install dependencies, generate the database, train the model and run the tests.
```bash
python -m pip install -r requirements.txt
python scraper_cron.py
python train_model.py
python -m pytest -v
```
Start the API.
```bash
python -m uvicorn app:app --reload
```
Open interactive API documentation to explore `/health`, `/api/v1/model-info` and `/api/v1/valuation`.
In a second terminal, activate the same environment from the project directory and launch the interface.
```bash
python -m streamlit run streamlit_app.py
```
---
<a id="reproducibility"></a>
🔁 Reproducibility
The listing generator and train/test split both use seed `42`. For a comparable run, start with a fresh database and check that training loads 1,500 active records. Save a copy of the original metadata before retraining if you want to compare results.
---
<a id="future"></a>
🔮 Limitations and Future Work
Validate the model on real Yerevan listings and, where available, signed lease prices.
Test on newer listings and separate neighborhoods to measure how well predictions transfer.
Compare landmark distances with walking time and access to public transport.
Calibrate the alert range on separate validation data and measure false alarms on independently reviewed listings.
---
<a id="references"></a>
📚 References
Rental Price Estimator repository
Google Colab notebook
Scikit-learn regression metrics
GeoPy distance calculations
