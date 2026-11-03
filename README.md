# 🤖 TOEFL iBT Evaluator (2026 Format)

An AI-powered hybrid evaluation system designed for the updated January 2026 TOEFL iBT format. This project combines a locally fine-tuned DeBERTa-v3 model for mathematically accurate scoring with a Groq-integrated Large Language Model (LLM) for detailed, pedagogical feedback.

## 🚀 Key Features
- **Hybrid AI Architecture:** DeBERTa-v3 acts as the strict scorer (evaluating grammar, cohesion, and syntax), while the Groq LLM acts as the tutor explaining the score based on standard rubrics.
- **2026 Format Ready:** Fully supports the new adaptive scoring system and the updated task types (Sentence building, Short email, Academic Discussion).
- **RAG Engine:** Uses ChromaDB and HuggingFace Embeddings to strictly ground LLM feedback in official ETS rubrics and prevent score hallucination.
- **Local Memory:** Persistent chat history and session management stored via local JSON architecture.
- **Dynamic Routing:** Automatically routes complex essays to the Deep Learning scorer and short conversational queries directly to the LLM.

## 🛠️ Tech Stack
- **Deep Learning & ML:** PyTorch, Transformers (HuggingFace), LightGBM, Scikit-learn
- **LLM & RAG:** LangChain, ChromaDB, Groq API (openai/gpt-oss-120b)
- **Frontend:** Streamlit

## ⚙️ Setup and Installation

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/YOUR_GITHUB_USERNAME/toefl-writing-ai.git](https://github.com/YOUR_GITHUB_USERNAME/toefl-writing-ai.git)
   cd toefl-writing-ai
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure Environment Variables:**
   Create a `.env` file in the root directory and add your Groq API key:
   ```env
   GROQ_API_KEY=your_api_key_here
   ```

4. **Initialize the Vector Database:**
   Run the RAG engine once to build the 2026 TOEFL knowledge base in ChromaDB:
   ```bash
   python src/rag_engine.py
   ```

## 🖥️ Usage

Launch the Streamlit user interface:
   ```bash
   streamlit run app/ui.py
   ```

> **Note:** Model weights (`.pkl`), DeBERTa tensors, and `.csv` training datasets are explicitly excluded from this repository via `.gitignore` due to GitHub file size limitations.

---
**Author:** Muhammet Sınacı