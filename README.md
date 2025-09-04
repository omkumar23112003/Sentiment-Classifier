# IMDb Sentiment Analysis (500 synthetic samples, Streamlit)

This is a lightweight machine learning project for sentiment analysis on synthetic IMDb-like reviews.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Train the Model

```bash
python train.py
```

Model will be saved in `models/imdb_model.joblib`.

## CLI Prediction

```bash
python predict.py --text "The movie was fantastic!"
```

## Run Streamlit App

```bash
streamlit run app.py
```

Then open http://localhost:8501 in your browser.
