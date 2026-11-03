from fastapi import FastAPI
from src.schemas import EssayInput
from src.llm_feedback import evaluate_essay
import uvicorn

app = FastAPI(title="TOEFL Writing Evaluator API", version="1.0")

@app.post("/evaluate")
async def evaluate(essay_input: EssayInput):
    feedback = evaluate_essay(essay_input)
    return feedback

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)