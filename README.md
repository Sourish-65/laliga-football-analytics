# LaLiga Football Prediction

Machine learning project for predicting Spanish LaLiga football match outcomes using XGBoost.

## Project Structure

```text
LaLiga_Football_Prediction/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   └── xgboost_model.pkl
│
├── src/
│   ├── data_collection.py
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── train_model.py
│   └── predict.py
│
├── app.py
├── requirements.txt
├── .env
└── README.md
```

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Configure environment variables in `.env` (for example, `FOOTBALL_DATA_API_KEY`).
3. Run data collection, preprocessing, and training (`python -m src.train_model`).
4. Launch the app:
   ```bash
   streamlit run app.py
   ```
