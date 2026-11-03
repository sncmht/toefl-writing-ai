import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent
MODEL_DIR = BASE_DIR / "models" / "deberta_scorer"

# Load the model into memory once (to be ready when FastAPI/Streamlit starts)
print("Loading DeBERTa-v3 model for the interface...")
tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR))
model.eval() # Disable dropout layers, maximize speed

def get_deberta_score(text: str) -> float:
    """Reads the text and returns a calibrated TOEFL score between 1.0 - 6.0 (in 0.5 increments)."""
    if not text or not text.strip():
        return 0.0
        
    inputs = tokenizer(text, truncation=True, max_length=512, return_tensors="pt")
    
    with torch.no_grad():
        outputs = model(**inputs)
        pred = outputs.logits.squeeze().item()
        
    # Round the continuous value (e.g., 4.38) to the nearest 0.5 TOEFL band (e.g., 4.5)
    final_score = np.clip(np.round(pred * 2) / 2, 1.0, 6.0)
    return float(final_score)

def generate_llm_prompt(user_input: str, predicted_score: float) -> str:
    """Prompt sent to the LLM enforcing the updated January 21, 2026 TOEFL iBT rules."""
    prompt = f"""You are an expert evaluator for the updated January 21, 2026 TOEFL iBT format.
The exam is now adaptive with a 1.0 - 6.0 scoring scale across all four sections.
- Reading & Listening: Adaptive difficulty (18-27 minutes).
- Speaking: Listen/repeat and interview-style questions (8 minutes).
- Writing: Sentence building, short emails, and a short academic discussion opinion (23 minutes).

An advanced Deep Learning scoring algorithm has evaluated the user's input and assigned it a STRICT score of {predicted_score} out of 6.0.

YOUR TASK:
Do NOT suggest a new score. Acknowledge the score of {predicted_score}/6.0. 
Using your knowledge of the 2026 TOEFL format, provide detailed, academic feedback explaining WHY this input received this specific score based on the relevant section's rubrics.

USER INPUT:
{user_input}

FEEDBACK:"""
    return prompt

# Test block
if __name__ == "__main__":
    sample_text = "I strongly belive that technology make our lifes better. because it is fast and we can talk to freinds easy."
    score = get_deberta_score(sample_text)
    print(f"\nAlgorithm Score: {score} / 6.0")
    print("\nRequest to the LLM:")
    print(generate_llm_prompt(sample_text, score))