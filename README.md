# Apartment Price Estimation in Shahroud, Iran

An end-to-end machine learning project: web scraping, data cleaning, geocoding, model training, evaluation and a Streamlit web app.

Smaller cities such as Shahroud have little tooling for estimating property prices. This project builds an estimator from real sale listings on [Divar](https://divar.ir), a popular Iranian classifieds website.

## Highlights

- **Full data pipeline** from raw listing pages to a model-ready dataset
- **Location feature engineering:** free-text street names are mapped to real neighborhoods with the Neshan geocoding API, with caching and retries
- **Leakage-aware target encoding:** during validation, neighborhood statistics come from the training folds only
- **Model comparison** of Ridge (baseline), Random Forest, XGBoost and CatBoost, tuned with Optuna
- **Explainability** with SHAP
- **Web app** showing a price estimate, an error-based range and similar listings

## Results

Final model: **CatBoost**, trained on log-price and selected by the lowest cross-validation MAE.

Five-fold evaluation of the final model (mean ± standard deviation across folds):

| Metric | Value |
|---|---|
| R² | 0.69 ± 0.01 |
| Mean absolute error | ~747 ± 29 million toman |

Model comparison (test set: 20% hold-out):

| Model | CV MAE (million toman) | Test MAE (million toman) | Test R² |
|---|---|---|---|
| Ridge (linear baseline) | 983 | 1,055 | 0.332 |
| Random Forest | 779 | 822 | 0.700 |
| XGBoost | 759 | 815 | 0.702 |
| CatBoost | 756 | 785 | 0.696 |

![Model comparison](images/model_comparison.png)

The tree-based models perform similarly and clearly outperform the linear baseline. Living area is the most important feature, followed by neighborhood.

## Pipeline

| Step | Script | Purpose |
|---|---|---|
| 1 | `get_links.py` | Collect listing URLs (Selenium) |
| 2 | `get_details.py` | Extract listing details |
| 3 | `update_database.py` | Merge new listings into the archive |
| 4 | `clean_data.py` | Parse Persian text, filter outliers, remove duplicates |
| 5 | `get_neighborhoods.py` | Geocode streets to neighborhoods |
| 6 | `train_model.py` | Tune, compare and save models |
| 7 | `evaluate_models.py` | Cross-validation, plots and SHAP |
| 8 | `app.py` | Streamlit web interface |

## Getting Started

```bash
git clone https://github.com/YeNaBeQe/house-price-prediction.git
cd house-price-prediction
pip install -r requirements.txt
```

Geocoding needs a [Neshan](https://platform.neshan.org) API key. Set the `NESHAN_API_KEY` environment variable. Scraping needs Microsoft Edge or Google Chrome.

Run the scripts in order:

```bash
python get_links.py
python get_details.py
python update_database.py
python clean_data.py
python get_neighborhoods.py
python train_model.py
python evaluate_models.py
streamlit run app.py
```

The dataset and trained model are not included in this repository, so you need to run the pipeline to generate them. Website changes may break the scraper. Please respect the website's terms of use.

The code comments, console messages and app interface are in Persian.

## Limitations

- The model only covers apartments priced between about 1.04 and 10 billion toman.
- Facade, materials, renovation and view are not captured.
- Some records have no identified neighborhood.
- Hyperparameters were tuned on 80% of the data used in the out-of-fold evaluation, so those scores may be slightly optimistic.
- Prices are asking prices from listings, not final sale prices.
- 
## Author

**Taha Shahedi**

B.Sc. final project in Computer Engineering, Damghan University

Supervisor: Dr. Reza Mortazavi

## Author

**Taha Shahedi**
B.Sc. final project in Computer Engineering, Damghan University
Supervisor: Dr. Reza Mortazavi
