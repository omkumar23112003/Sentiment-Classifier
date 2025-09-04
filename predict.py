import argparse
import joblib

parser = argparse.ArgumentParser()
parser.add_argument("--text", type=str, required=True)
args = parser.parse_args()

model = joblib.load("models/imdb_model.joblib")
pred = model.predict([args.text])[0]
prob = model.predict_proba([args.text])[0][1]

print(f"Prediction: {'Positive' if pred==1 else 'Negative'} (prob={prob:.3f})")
