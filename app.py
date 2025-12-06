import os
import streamlit as st
from typing import List
from dotenv import load_dotenv

from core.rag_pipeline import RAGConfig, load_pdfs, chunk_documents, build_or_load_vectorstore, get_retriever
from core.agent_tools import make_retriever_tool, make_summarizer_tool, make_solver_tool
from core.router import classify_query
from core.llm import load_hf_llm, generate_answer
from core.agentic import build_langchain_agent

load_dotenv()

st.set_page_config(page_title="EduMentor AI", page_icon="🎓", layout="wide")
st.title("EduMentor AI: Agentic RAG Tutor for JEE/NEET")

# Sidebar: Data management
st.sidebar.header("Data & Settings")

data_dir = os.path.join("data")
os.makedirs(data_dir, exist_ok=True)

uploaded_files = st.sidebar.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True)
if uploaded_files:
    for uf in uploaded_files:
        with open(os.path.join(data_dir, uf.name), "wb") as f:
            f.write(uf.getbuffer())
    st.sidebar.success(f"Uploaded {len(uploaded_files)} file(s)")

# Prepare RAG index
pdf_paths: List[str] = [os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith(".pdf")]
if len(pdf_paths) == 0:
    st.info("Add your domain PDFs (NCERT, notes) to the data/ folder or upload from sidebar")

cfg = RAGConfig()

if st.sidebar.button("Build/Load Index"):
    with st.spinner("Preparing RAG index..."):
        vs = None
        if pdf_paths:
            docs = load_pdfs(pdf_paths)
            chunks = chunk_documents(docs, cfg)
            vs = build_or_load_vectorstore(chunks, cfg)
        else:
            if os.path.exists(cfg.index_path):
                # Load existing index
                vs = build_or_load_vectorstore([], cfg)
            else:
                st.sidebar.warning("No PDFs found and no existing index. Upload PDFs to build the index.")
        if vs is not None:
            st.session_state["retriever"] = get_retriever(vs)
            st.sidebar.success("Index ready")

# Load LLM
if "llm" not in st.session_state:
    with st.spinner("Loading language model..."):
        tokenizer, model, device = load_hf_llm()
        st.session_state["llm"] = (tokenizer, model, device)

# Tools
retriever_tool = None
if "retriever" in st.session_state:
    retriever_tool = make_retriever_tool(st.session_state["retriever"])
summarizer_tool = make_summarizer_tool()
solver_tool = make_solver_tool()

# Chat input
query = st.text_input("Ask a question (e.g., 'Explain Gauss law for NEET level')")

agent_mode = st.sidebar.checkbox("Use Agentic mode (LangChain agent)", value=False)

if st.button("Get Answer") and query:
    route = classify_query(query)

    retrieved_text = ""
    if retriever_tool:
        retrieved_text = retriever_tool.run(query)

    tokenizer, model, device = st.session_state["llm"]

    if agent_mode:
        tools = []
        if retriever_tool:
            tools.append(retriever_tool)
        tools += [summarizer_tool, solver_tool]
        agent = build_langchain_agent(tokenizer, model, device, tools)
        with st.spinner("Agent reasoning and answering..."):
            output = agent.run(query)
        st.subheader("Answer")
        st.write(output)
    else:
        tool_outputs = []
        if route.kind in ("concept", "definition", "formula"):
            tool_outputs.append(summarizer_tool.run(retrieved_text))
        elif route.kind == "numerical":
            tool_outputs.append(solver_tool.run(retrieved_text))
        else:
            tool_outputs.append(summarizer_tool.run(retrieved_text))
            tool_outputs.append(solver_tool.run(retrieved_text))

        context_block = "\n\n".join([retrieved_text] + tool_outputs)

        prompt = f"""
You are EduMentor AI, a helpful tutor for JEE/NEET students.
Use the provided context to produce an accurate, syllabus-aligned, step-by-step explanation.
Cite key sources by numbering if possible.

Question: {query}

Context:\n{context_block}

Answer in a structured way with headings and bullet points.
"""

        with st.spinner("Generating answer..."):
            output = generate_answer(tokenizer, model, device, prompt)
        st.subheader("Answer")
        st.write(output)

    if retrieved_text:
        with st.expander("Retrieved Sources"):
            st.write(retrieved_text)

st.caption("Built with LangChain, HuggingFace, and FAISS. Upload PDFs and click 'Build/Load Index'.")