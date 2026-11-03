import os
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import cohen_kappa_score
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)

BASE_DIR = Path(__file__).parent.parent
ASAP_PATH = BASE_DIR / "data" / "ASAP2_train_sourcetexts.csv"
ELLIPSE_PATH = BASE_DIR / "data" / "ELLIPSE.csv"
MODEL_DIR = BASE_DIR / "models" / "deberta_scorer"

def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = predictions.flatten()
    
    # Round continuous predictions to the nearest 0.5 increment (Covers both ASAP and ELLIPSE logic)
    preds_rounded = np.clip(np.round(predictions * 2) / 2, 1.0, 6.0)
    labels_rounded = np.clip(np.round(labels * 2) / 2, 1.0, 6.0)
    
    # Convert to 0-10 integer classes for QWK calculation
    preds_int = np.round((preds_rounded - 1.0) * 2).astype(int)
    labels_int = np.round((labels_rounded - 1.0) * 2).astype(int)
    
    qwk = cohen_kappa_score(labels_int, preds_int, weights="quadratic")
    return {"qwk": qwk}

def main():
    print("1. Loading and Merging Datasets (ASAP 2.0 + ELLIPSE)...")
    
    # ASAP 2.0 Data (Directly 1-6 scores)
    df_asap = pd.read_csv(ASAP_PATH)
    df_asap = df_asap[["full_text", "score"]].rename(columns={"score": "label"})
    df_asap["label"] = df_asap["label"].astype(float)
    
    # ELLIPSE Data (Linearly mapping 1-5 scores to TOEFL 1-6 range)
    df_ellipse = pd.read_csv(ELLIPSE_PATH)
    df_ellipse["label"] = 1.0 + (df_ellipse["Overall"] - 1.0) * 1.25
    df_ellipse = df_ellipse[["full_text", "label"]]
    
    # Concatenate the two datasets vertically
    df_combined = pd.concat([df_asap, df_ellipse], ignore_index=True)
    print(f"Total Merged Essays Count: {len(df_combined)}")
    
    # Rounding scores to integers to create labels for stratified split
    stratify_labels = np.round(df_combined["label"]).astype(int)
    
    # 15% Validation Set is sufficient since the dataset is large
    train_df, val_df = train_test_split(
        df_combined, 
        test_size=0.15, 
        random_state=42, 
        stratify=stratify_labels
    )
    
    train_dataset = Dataset.from_pandas(train_df)
    val_dataset = Dataset.from_pandas(val_df)

    print("2. Loading DeBERTa-v3 Tokenizer and Model...")
    model_name = "microsoft/deberta-v3-small"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=1)

    def tokenize_function(examples):
        return tokenizer(examples["full_text"], truncation=True, max_length=512)

    print("3. Tokenizing texts...")
    tokenized_train = train_dataset.map(tokenize_function, batched=True)
    tokenized_val = val_dataset.map(tokenize_function, batched=True)

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    print("4. Setting Training Parameters...")
    training_args = TrainingArguments(
        output_dir=str(MODEL_DIR),
        learning_rate=2e-5,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=4,
        num_train_epochs=3,
        weight_decay=0.01,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="qwk",
        fp16=True,
        report_to="none"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    print("5. Starting Deep Learning Training (Hybrid Dataset - Target QWK: 0.80+)...")
    trainer.train()

    print(f"6. Saving the champion model: {MODEL_DIR}")
    trainer.save_model(str(MODEL_DIR))
    tokenizer.save_pretrained(str(MODEL_DIR))
    print("Process Completed!")

if __name__ == "__main__":
    main()