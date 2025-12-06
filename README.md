# EduMentor AI: An Agentic RAG Tutor for JEE/NEET Students

This repository contains a production-style Python project implementing an AI-powered tutoring assistant for 11th–12th grade JEE/NEET aspirants.

Features
- Student-friendly interface (Streamlit)
- Document ingestion (PDFs/notes) and chunking
- HuggingFace sentence-transformer embeddings
- FAISS vector store for fast retrieval
- LangChain-based RAG pipeline
- Agentic workflow: classify query type and route to tools (retriever, summarizer, step-by-step solver)
- Generative answers using HuggingFace LLM
- Environment-managed secrets with .env

Quick Start
1. Create a virtual environment and install dependencies:
   - python -m venv .venv
   - .venv\\Scripts\\Activate.ps1 (Windows) or source .venv/bin/activate (Linux/Mac)
   - pip install -r requirements.txt
2. Prepare data: put PDFs in data/ folder
3. Run the app:
   - streamlit run app.py

Project Structure
- app.py – Streamlit app UI and orchestration
- core/
  - rag_pipeline.py – RAG components (loader, chunker, embeddings, vector store)
  - agent_tools.py – Agent tools (retriever, summarizer, step-by-step explainer)
  - llm.py – HuggingFace LLM setup
  - router.py – Query classification and tool routing
- data/ – Place domain PDFs (NCERT, notes)
- .env – environment variables (optional)

Notes
- Models: default to lightweight open models; can be configured via env.
- Security: do not commit secrets.