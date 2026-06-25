import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

FEATURES = ["Recency", "Frequency", "Monetary"]

def _scale(df):
    scaler = StandardScaler()
    return scaler.fit_transform(df[FEATURES])

def elbow_scores(df: pd.DataFrame):
    X = _scale(df)
    inertias, silhouettes = [], []
    for k in range(2, 11):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X)
        inertias.append(round(km.inertia_, 2))
        silhouettes.append(round(silhouette_score(X, labels), 4))
    return inertias, silhouettes

def run_kmeans(df: pd.DataFrame, k: int) -> pd.DataFrame:
    X = _scale(df)
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    df = df.copy()
    df["Cluster"] = km.fit_predict(X)
    return df
