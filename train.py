import joblib
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import classification_report, accuracy_score, f1_score
from data_utils import load_data
from model_utils import build_pipeline
import json
import os

X, y = load_data("data_imdb_500.csv")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

pipe = build_pipeline()

param_dist = {
    "tfidf__max_features": [100, 500, 1000],
    "tfidf__ngram_range": [(1,1), (1,2)],
    "clf__C": [0.1, 1, 5]
}

search = RandomizedSearchCV(pipe, param_distributions=param_dist, n_iter=3, scoring="f1", cv=3, verbose=1, random_state=42)
search.fit(X_train, y_train)

y_pred = search.predict(X_test)

metrics = {
    "accuracy": accuracy_score(y_test, y_pred),
    "f1": f1_score(y_test, y_pred),
    "report": classification_report(y_test, y_pred, output_dict=True)
}

os.makedirs("models", exist_ok=True)
joblib.dump(search.best_estimator_, "models/imdb_model.joblib")

with open("metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print("Training done. Model saved to models/imdb_model.joblib")
