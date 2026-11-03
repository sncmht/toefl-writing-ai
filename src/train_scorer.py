import os
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import cohen_kappa_score, mean_squared_error
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from langchain_huggingface import HuggingFaceEmbeddings
import lightgbm as lgb

from src.feature_engineering import extract_features_df

BASE_DIR = Path(__file__).parent.parent
DATA_PATH = BASE_DIR / "data" / "ELLIPSE.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

TARGET_COLS = ["Overall", "Cohesion", "Syntax", "Vocabulary", "Grammar"]
TOEFL_BANDS = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0])

def scale_to_toefl(score_series: pd.Series) -> np.ndarray:
    """Linearly converts the 1.0 - 5.0 scale to the 1.0 - 6.0 TOEFL scale."""
    return 1.0 + (score_series.values - 1.0) * 1.25

def snap_to_half_bands(preds: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Rounds continuous predictions to 1.0 - 6.0 (in 0.5 increments) bands based on given thresholds."""
    indices = np.digitize(preds, thresholds)
    return TOEFL_BANDS[indices]

def compute_qwk(y_true_continuous: np.ndarray, y_pred_continuous: np.ndarray, thresholds: np.ndarray) -> float:
    """Converts 0.5 bands to integer classes from 0-10 and calculates the official QWK."""
    y_true_snapped = np.round(y_true_continuous * 2) / 2
    y_pred_snapped = snap_to_half_bands(y_pred_continuous, thresholds)
    
    y_true_int = np.clip(np.round((y_true_snapped - 1.0) * 2).astype(int), 0, 10)
    y_pred_int = np.clip(np.round((y_pred_snapped - 1.0) * 2).astype(int), 0, 10)
    return cohen_kappa_score(y_true_int, y_pred_int, weights="quadratic")

def optimize_thresholds(y_true: np.ndarray, oof_preds: np.ndarray) -> np.ndarray:
    """Finds the threshold values that maximize the QWK score using Nelder-Mead optimization."""
    init_thresholds = np.array([1.25, 1.75, 2.25, 2.75, 3.25, 3.75, 4.25, 4.75, 5.25, 5.75])
    
    def loss_func(thresholds):
        if not np.all(np.diff(thresholds) > 0.05):
            return 1.0
        return -compute_qwk(y_true, oof_preds, thresholds)

    res = minimize(loss_func, init_thresholds, method="Nelder-Mead", options={"maxiter": 600})
    return np.sort(res.x)

def main():
    print("1. Reading ELLIPSE dataset...")
    df = pd.read_csv(DATA_PATH)
    texts = df["full_text"].fillna("").tolist()

    print("2. Extracting Linguistic Features (Feature Engineering)...")
    ling_df = extract_features_df(texts)

    print("3. Calculating TF-IDF + SVD features...")
    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words="english")
    svd = TruncatedSVD(n_components=50, random_state=42)
    tfidf_svd = svd.fit_transform(tfidf.fit_transform(texts))
    tfidf_cols = [f"svd_{i}" for i in range(50)]

    print("4. Extracting Deep Learning Embeddings (all-MiniLM-L6-v2)...")
    embedder = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    embeddings = np.array(embedder.embed_documents(texts))
    emb_cols = [f"emb_{i}" for i in range(embeddings.shape[1])]

    X = pd.concat([
        ling_df.reset_index(drop=True),
        pd.DataFrame(tfidf_svd, columns=tfidf_cols),
        pd.DataFrame(embeddings, columns=emb_cols)
    ], axis=1)

    print(f"Total Feature Space Dimension: {X.shape}")

    # Stratified K-Fold (Stratification based on Overall score)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    stratify_labels = df["Overall"].astype(str)

    models_dict = {col: [] for col in TARGET_COLS}
    oof_predictions = {col: np.zeros(len(df)) for col in TARGET_COLS}

    print("\n5. Starting 5-Fold LightGBM Multi-Output Training...")
    for col in TARGET_COLS:
        y_scaled = scale_to_toefl(df[col])
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(X, stratify_labels)):
            X_train, y_train = X.iloc[train_idx], y_scaled[train_idx]
            X_val, y_val = X.iloc[val_idx], y_scaled[val_idx]

            model = lgb.LGBMRegressor(
                n_estimators=1000,
                learning_rate=0.03,
                num_leaves=31,
                subsample_for_bin=5000,
                colsample_bytree=0.8,
                subsample=0.8,
                random_state=42 + fold,
                n_jobs=-1,
                verbose=-1
            )

            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
            )

            oof_predictions[col][val_idx] = model.predict(X_val)
            models_dict[col].append(model)

        rmse = np.sqrt(mean_squared_error(y_scaled, oof_predictions[col]))
        default_thresh = np.array([1.25, 1.75, 2.25, 2.75, 3.25, 3.75, 4.25, 4.75, 5.25, 5.75])
        raw_qwk = compute_qwk(y_scaled, oof_predictions[col], default_thresh)
        print(f" -> [{col}] OOF RMSE: {rmse:.4f} | Standard Threshold QWK: {raw_qwk:.4f}")

    print("\n6. Performing Nelder-Mead QWK Threshold Optimization for Overall Score...")
    y_overall_scaled = scale_to_toefl(df["Overall"])
    best_thresholds = optimize_thresholds(y_overall_scaled, oof_predictions["Overall"])
    opt_qwk = compute_qwk(y_overall_scaled, oof_predictions["Overall"], best_thresholds)
    print(f" -> Optimized Overall QWK Score: {opt_qwk:.4f}")
    print(f" -> Calibrated Cut-off Points: {np.round(best_thresholds, 3)}")

    artifact = {
        "models": models_dict,
        "tfidf": tfidf,
        "svd": svd,
        "thresholds": best_thresholds,
        "feature_names": X.columns.tolist()
    }
    save_path = MODEL_DIR / "toefl_scorer.pkl"
    joblib.dump(artifact, save_path)
    print(f"\nSuccess! All models and calibration parameters saved: {save_path}")

if __name__ == "__main__":
    main()