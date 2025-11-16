
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pickle

from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

st.title("Breast Cancer ML Pipeline (PCA + Models)")

RANDOM_STATE = 42
TEST_SIZE = 0.20

def load_and_explore():
    data = load_breast_cancer()
    X = data.data
    y = data.target
    feature_names = data.feature_names
    target_names = data.target_names
    df = pd.DataFrame(X, columns=feature_names)
    df['target'] = y
    return X, y, df, feature_names, target_names

def preprocess_and_split(X, y):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    return X_train, X_test, y_train, y_test, scaler

def pca_analysis(X_train, X_test):
    pca_full = PCA()
    pca_full.fit(X_train)
    explained = pca_full.explained_variance_ratio_
    cumsum = np.cumsum(explained)
    n_95 = int(np.searchsorted(cumsum, 0.95, side='right') + 1)
    pca_95 = PCA(n_components=n_95, random_state=RANDOM_STATE)
    X_train_p95 = pca_95.fit_transform(X_train)
    X_test_p95 = pca_95.transform(X_test)
    return X_train_p95, X_test_p95, pca_95, explained, cumsum

def train_and_evaluate(X_train_pca, X_test_pca, y_train, y_test):
    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
        "SVM (RBF)": SVC(kernel='rbf', probability=False, random_state=RANDOM_STATE)
    }
    results = {}
    for name, model in models.items():
        model.fit(X_train_pca, y_train)
        y_pred = model.predict(X_test_pca)
        acc = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        rep = classification_report(y_test, y_pred, target_names=['malignant', 'benign'])
        results[name] = {"model": model, "accuracy": acc, "cm": cm, "report": rep}
    best = max(results, key=lambda k: results[k]['accuracy'])
    return results, best

st.subheader("Run ML Pipeline")
if st.button("Start Training & Analysis"):
    X, y, df, feature_names, target_names = load_and_explore()
    st.write("Dataset Loaded:", df.head())

    X_train, X_test, y_train, y_test, scaler = preprocess_and_split(X, y)
    st.write("Data Scaled.")

    X_train_p95, X_test_p95, pca_95, explained, cumsum = pca_analysis(X_train, X_test)
    st.write("PCA Completed.")

    fig, ax = plt.subplots()
    ax.bar(range(1, 11), explained[:10])
    st.pyplot(fig)

    results, best = train_and_evaluate(X_train_p95, X_test_p95, y_train, y_test)
    st.write("Best Model:", best)
    st.json({k: float(v['accuracy']) for k,v in results.items()})

    st.success("Pipeline Finished!")
