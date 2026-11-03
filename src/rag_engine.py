import json
import os
import shutil
from pathlib import Path
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

BASE_DIR = Path(__file__).parent.parent
DATA_PATH = BASE_DIR / "data" / "toefl_knowledge.json"
CHROMA_PATH = BASE_DIR / "data" / "chroma_db"

def get_vectorstore(force_rebuild=False):
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # If force rebuild is triggered, forcefully delete the old database folder
    if force_rebuild and os.path.exists(CHROMA_PATH):
        shutil.rmtree(CHROMA_PATH, ignore_errors=True)

    # If the folder exists and force_rebuild is not requested, load the existing one
    if not force_rebuild and os.path.exists(CHROMA_PATH) and os.listdir(CHROMA_PATH):
        vectorstore = Chroma(persist_directory=str(CHROMA_PATH), embedding_function=embeddings)
        return vectorstore
    
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    documents = []
    for item in data:
        page_content = (
            f"Task Type: {item.get('task_type')}\n"
            f"Prompt: {item.get('prompt_text')}\n"
            f"Sample Essay (Score: {item.get('score')}): {item.get('sample_essay')}\n"
            f"ETS Feedback: {item.get('feedback')}"
        )
        
        metadata = {
            "task_type": item.get("task_type", ""),
            "score": item.get("score", 0)
        }
        doc = Document(page_content=page_content, metadata=metadata)
        documents.append(doc)

    vectorstore = Chroma.from_documents(
        documents,
        embeddings,
        persist_directory=str(CHROMA_PATH)
    )
    return vectorstore

def retrieve_similar_examples(task_type: str, prompt_text: str, k=2) -> str:
    vectorstore = get_vectorstore(force_rebuild=False)
    search_query = f"{task_type}\n{prompt_text}"
    
    docs = vectorstore.similarity_search(search_query, k=k)
    
    retrieved_context = "\n\n---\n\n".join([doc.page_content for doc in docs])
    return retrieved_context

if __name__ == "__main__":
    print("Cleaning old vector database and creating from scratch...")
    db = get_vectorstore(force_rebuild=True)
    print("Success! Collection count:", db._collection.count())