import os
import platform
import tempfile
from pathlib import Path
import fitz  # PyMuPDF
import streamlit as st
from chromadb.config import Settings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

CHROMA_DIR = Path("chroma_db")
COLLECTION_NAME = "university_docs"
EMBEDDING_MODEL = "qwen3-embedding:0.6b"
LLM_MODEL = "llama3.2:3b"

PROMPT_TEMPLATE = """You are a helpful University AI Assistant.
Answer the user's question using ONLY the provided context from university documents.
If the answer is not in the provided documents, say you cannot find it in the uploaded documents.
Cite sources like [Source 1], page X using the numbered blocks in the context.

Context:
{context}

Question:
{question}

Answer:"""


@st.cache_resource
def get_embeddings() -> OllamaEmbeddings:
    return OllamaEmbeddings(model=EMBEDDING_MODEL)


@st.cache_resource
def get_llm() -> ChatOllama:
    return ChatOllama(model=LLM_MODEL, temperature=0.2)


@st.cache_resource
def get_vectorstore() -> Chroma:
    client_settings = None
    if platform.system() == "Windows":
        client_settings = Settings(
            anonymized_telemetry=False,
            chroma_api_impl="chromadb.api.segment.SegmentAPI",
            is_persistent=True,
            persist_directory=str(CHROMA_DIR),
        )
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(CHROMA_DIR),
        client_settings=client_settings,
    )


def extract_docs_from_uploaded_pdfs(uploaded_files) -> list[Document]:
    docs: list[Document] = []
    for uploaded_file in uploaded_files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = Path(tmp.name)

        try:
            pdf = fitz.open(tmp_path)
            for page_idx in range(len(pdf)):
                text = pdf[page_idx].get_text("text").strip()
                if text:
                    docs.append(
                        Document(
                            page_content=text,
                            metadata={
                                "source": uploaded_file.name,
                                "page": page_idx + 1,
                            },
                        )
                    )
            pdf.close()
        finally:
            if tmp_path.exists():
                tmp_path.unlink()

    return docs


def index_uploaded_pdfs(uploaded_files) -> int:
    raw_docs = extract_docs_from_uploaded_pdfs(uploaded_files)
    if not raw_docs:
        return 0

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(raw_docs)

    vectorstore = get_vectorstore()
    vectorstore.add_documents(chunks)
    return len(chunks)


def get_stored_pdf_names() -> list[str]:
    if not CHROMA_DIR.exists():
        return []
    try:
        data = get_vectorstore().get(include=["metadatas"])
        names = set()
        for meta in data.get("metadatas") or []:
            if not meta:
                continue
            src = meta.get("source") or meta.get("source_file")
            if src:
                names.add(os.path.basename(str(src)))
        return sorted(names)
    except Exception:
        return []


def format_docs(docs) -> str:
    blocks = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source") or doc.metadata.get("source_file") or "Unknown PDF"
        page = doc.metadata.get("page", "N/A")
        blocks.append(f"[Source {i}] ({source}, page {page})\n{doc.page_content}")
    return "\n\n".join(blocks)


def answer_question(question: str, k: int = 4) -> tuple[str, list[Document]]:
    vectorstore = get_vectorstore()
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    retrieved_docs = retriever.invoke(question)

    context_str = format_docs(retrieved_docs)
    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    chain = prompt | get_llm() | StrOutputParser()

    response = chain.invoke({"context": context_str, "question": question})
    return response, retrieved_docs


def apply_reference_css() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #f4f1ea;
            color: #1f2421;
        }
        section[data-testid="stSidebar"] {
            background-color: #efeae1;
            border-right: 1px solid #dcd5c9;
        }
        .app-title {
            font-size: 2.35rem;
            font-weight: 700;
            color: #1c1f1d;
            margin-bottom: 0.15rem;
            letter-spacing: -0.02em;
        }
        .app-subtitle {
            color: #5c625e;
            font-size: 0.95rem;
            margin-bottom: 1.5rem;
        }
        .section-heading {
            font-size: 1.5rem;
            font-weight: 600;
            color: #1f2421;
            margin-top: 0.5rem;
            margin-bottom: 1rem;
        }
        [data-testid="stChatMessage"] {
            background-color: #faf8f5;
            border: 1px solid #e2ddd3;
            border-radius: 10px;
            padding: 0.9rem 1.1rem;
            margin-bottom: 0.7rem;
        }
        div.stButton > button {
            background-color: #e4ded3;
            color: #1f2421;
            border: 1px solid #cfc7b8;
            border-radius: 8px;
            font-weight: 500;
        }
        div.stButton > button:hover {
            background-color: #d9d1c3;
            border-color: #bfb5a3;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="University AI Assistant",
        page_icon="🎓",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_reference_css()

    with st.sidebar:
        st.markdown("### Knowledge Base")
        uploaded_files = st.file_uploader(
            "Upload university PDF documents",
            type=["pdf"],
            accept_multiple_files=True,
        )
        top_k = st.slider("Retrieved chunks (top-k)", min_value=2, max_value=10, value=4)

        if st.button("Process Documents", use_container_width=True):
            if uploaded_files:
                with st.spinner("Processing and indexing PDFs..."):
                    num_chunks = index_uploaded_pdfs(uploaded_files)
                if num_chunks > 0:
                    st.success(f"Indexed {num_chunks} chunks.")
                    st.rerun()
                else:
                    st.warning("No extractable text found in the uploaded PDF(s).")
            else:
                st.info("Upload at least one PDF file first.")

        st.markdown("---")
        st.markdown("### Stored Documents")
        stored_pdfs = get_stored_pdf_names()
        st.markdown(f"**PDF files:** {len(stored_pdfs)}")
        if stored_pdfs:
            for pdf_name in stored_pdfs:
                st.caption(pdf_name)
        else:
            st.caption("No indexed PDFs yet.")

    st.markdown('<div class="app-title">University AI Assistant</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="app-subtitle">Document-based University Knowledge System</div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="section-heading">Ask the University Assistant</div>', unsafe_allow_html=True)

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_query = st.chat_input("Ask a question about the university...")
    if user_query:
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            with st.spinner("Searching documents..."):
                try:
                    reply, sources = answer_question(user_query, k=top_k)
                    st.markdown(reply)

                    if sources:
                        with st.expander("View Retrieved Sources"):
                            for idx, doc in enumerate(sources, start=1):
                                src = doc.metadata.get("source") or doc.metadata.get("source_file") or "Unknown"
                                pg = doc.metadata.get("page", "N/A")
                                st.markdown(f"**[Source {idx}] {src}** — page {pg}")
                                st.caption(doc.page_content[:400] + ("..." if len(doc.page_content) > 400 else ""))
                except Exception as exc:
                    reply = f"Error querying RAG pipeline: {exc}"
                    st.error(reply)

        st.session_state.messages.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
