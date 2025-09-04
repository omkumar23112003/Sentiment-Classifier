import pandas as pd

def load_data(path="data_imdb_500.csv"):
    df = pd.read_csv(path)
    df['sentiment'] = df['sentiment'].map({'positive': 1, 'negative': 0})
    return df['review'], df['sentiment']
