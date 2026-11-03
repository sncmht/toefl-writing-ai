import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from langchain_huggingface import HuggingFaceEmbeddings
from src.feature_engineering import extract_features_df

BASE_DIR = Path(__file__).parent.parent
MODEL_PATH = BASE_DIR / "models" / "toefl_scorer.pkl"

# Load models and transformers into memory once
try:
    artifact = joblib.load(MODEL_PATH)
    models = artifact["models"]
    tfidf = artifact["tfidf"]
    svd = artifact["svd"]
    thresholds = artifact["thresholds"]
    feature_names = artifact["feature_names"]
    embedder = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
except Exception as e:
    print(f"Error occurred while loading the model: {e}")
    artifact = None

TOEFL_BANDS = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0])

def snap_to_half_bands(pred: float, thresholds: np.ndarray) -> float:
    """Rounds the continuous prediction to the 1.0 - 6.0 band based on optimized thresholds."""
    index = np.digitize([pred], thresholds)[0]
    return float(TOEFL_BANDS[index])

def predict_essay_scores(text: str) -> dict:
    """Takes raw text, extracts features, and returns TOEFL sub/main scores."""
    if not artifact or not text.strip():
        return {"Overall": 0.0, "error": "Model could not be loaded or text is empty."}

    # 1. Linguistic Features
    ling_df = extract_features_df([text])

    # 2. TF-IDF + SVD
    tfidf_vec = tfidf.transform([text])
    svd_vec = svd.transform(tfidf_vec)
    tfidf_cols = [f"svd_{i}" for i in range(svd_vec.shape[1])]
    tfidf_df = pd.DataFrame(svd_vec, columns=tfidf_cols)

    # 3. Dense Embeddings
    emb_vec = np.array(embedder.embed_documents([text]))
    emb_cols = [f"emb_{i}" for i in range(emb_vec.shape[1])]
    emb_df = pd.DataFrame(emb_vec, columns=emb_cols)

    # 4. Combine Features
    X_infer = pd.concat([ling_df.reset_index(drop=True), tfidf_df, emb_df], axis=1)
    
    # Make the column order exactly the same as training (to prevent potential mismatches)
    X_infer = X_infer[feature_names]

    # 5. Get Predictions from Models (5-Fold average)
    scores = {}
    for col, fold_models in models.items():
        fold_preds = [model.predict(X_infer)[0] for model in fold_models]
        mean_pred = np.mean(fold_preds)
        
        # Threshold optimization only for Overall (we can apply standard rounding to others)
        if col == "Overall":
            final_score = snap_to_half_bands(mean_pred, thresholds)
        else:
            # Round sub-scores directly to the nearest 0.5 increment
            final_score = float(np.clip(np.round(mean_pred * 2) / 2, 1.0, 6.0))
            
        scores[col] = final_score

    return scores