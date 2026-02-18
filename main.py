import streamlit as st
import os
import numpy as np
import faiss
from dotenv import load_dotenv
import pandas as pd

# --- Core RAG & AI Libraries ---
#from google import genai
import google.generativeai as genai
from langchain_core.documents import Document as LangchainDocument
from langchain_text_splitters import RecursiveCharacterTextSplitter

# --- Document Parsing Libraries ---
from docx import Document
import PyPDF2

# --- Load Environment Variables ---
# Create a .env file in your project root and add your GOOGLE_API_KEY
load_dotenv()

# --- Google Gemini Client Initialization ---
def initiate_gemini_client():
    """Initializes the Google Generative AI client with the API key."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        st.error("GOOGLE_API_KEY not found. Please set it in your .env file.")
        st.stop()
    try:
        # Assuming this custom client initialization is correct for your environment
        genai.configure(api_key=api_key)
        return genai
    except Exception as e:
        st.error(f"Failed to initialize Gemini client: {e}")
        st.stop()

# --- Document Parsing Functions ---
# These functions now return a list of LangchainDocument objects for consistency.

def parse_txt_from_stream(file_stream, filename: str) -> list[LangchainDocument]:
    """Parses a text file into a single document."""
    text = file_stream.getvalue().decode('utf-8')
    return [LangchainDocument(page_content=text, metadata={"source": filename})]

def parse_docx_from_stream(file_stream, filename: str) -> list[LangchainDocument]:
    """Parses a .docx file into a single document."""
    document = Document(file_stream)
    text = "\n".join([p.text for p in document.paragraphs])
    return [LangchainDocument(page_content=text, metadata={"source": filename})]

def parse_pdf_from_stream(file_stream, filename: str) -> list[LangchainDocument]:
    """Parses a .pdf file into a single document."""
    reader = PyPDF2.PdfReader(file_stream)
    text = "\n".join([page.extract_text() for page in reader.pages if page.extract_text()])
    return [LangchainDocument(page_content=text, metadata={"source": filename})]

def parse_excel_from_stream(file_stream, filename: str) -> list[LangchainDocument]:
    """Parses a multi-sheet .xlsx file, treating each row as a document."""
    documents = []
    try:
        with pd.ExcelFile(file_stream) as xls:
            for sheet_name in xls.sheet_names:
                df = pd.read_excel(xls, sheet_name=sheet_name)
                df = df.fillna('')  # Replace NaN with empty strings for cleaner text
                for index, row in df.iterrows():
                    row_content = ", ".join([f"{col}: {val}" for col, val in row.items() if str(val).strip()])
                    if not row_content:  # Skip empty rows
                        continue
                    doc = LangchainDocument(
                        page_content=row_content,
                        metadata={
                            "source_file": filename,
                            "source_sheet": sheet_name,
                            "row_number": index + 2  # Excel rows are 1-based, plus header
                        }
                    )
                    documents.append(doc)
    except Exception as e:
        st.error(f"Error parsing Excel file '{filename}': {e}")
        return []
    return documents

def extract_documents_from_uploaded_file(uploaded_file):
    """Detects file type and uses the appropriate parser. Returns a list of LangchainDocument objects."""
    file_extension = os.path.splitext(uploaded_file.name)[1].lower()
    parsers = {
        '.txt': parse_txt_from_stream,
        '.docx': parse_docx_from_stream,
        '.pdf': parse_pdf_from_stream,
        '.xlsx': parse_excel_from_stream,
    }
    parser_func = parsers.get(file_extension)
    if parser_func:
        return parser_func(uploaded_file, uploaded_file.name)
    else:
        st.warning(f"Unsupported file type: {file_extension}. Skipping this file.")
        return None

# --- RAG Core Logic ---

class VectorStore:
    """A simple in-memory vector store using FAISS."""
    def __init__(self):
        self.chunks = []
        self.embeddings = None
        self.index = None
        self.documents_processed = []

    def add_documents(self, new_chunks, new_embeddings, doc_name):
        """Adds new documents to the store and rebuilds the index."""
        if doc_name in self.documents_processed:
            st.warning(f"Document '{doc_name}' has already been processed. Skipping.")
            return

        if not new_chunks or not new_embeddings:
            st.warning(f"No content found in '{doc_name}'. Skipping.")
            return

        self.chunks.extend(new_chunks)
        if self.embeddings is None:
            self.embeddings = np.array(new_embeddings, dtype='float32')
        else:
            self.embeddings = np.vstack([self.embeddings, np.array(new_embeddings, dtype='float32')])

        dimension = self.embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(self.embeddings)
        self.documents_processed.append(doc_name)
        st.success(f"Successfully processed and indexed '{doc_name}'.")

    def search(self, client, query, k=5):
        """Searches the vector store for the most similar chunks."""
        if self.index is None:
            return []

        query_embedding = get_embeddings(client, [query], task_type="RETRIEVAL_QUERY")[0]
        query_embedding_np = np.array([query_embedding], dtype='float32')
        distances, indices = self.index.search(query_embedding_np, k)
        return [self.chunks[i] for i in indices[0]]

def chunk_documents(documents: list[LangchainDocument]) -> list[str]:
    """Splits a list of documents into smaller text chunks."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    split_docs = splitter.split_documents(documents)
    return [doc.page_content for doc in split_docs]

def get_embeddings(client, chunks: list[str], task_type="RETRIEVAL_DOCUMENT"):
    """Generates embeddings for a list of text chunks using Gemini."""
    embeddings = []
    for chunk in chunks:
        try:
            response = client.embed_content(
                model="models/gemini-embedding-001",
                content=chunk,
                task_type=task_type
            )
            embeddings.append(response['embedding'])
        except Exception as e:
            st.error(f"Failed to get embedding for a chunk. Error: {e}")
    return embeddings

# --- Main Application UI ---

def main():
    # ═══════════════════════════════════════════════════════════════
    # 🎨 PAGE CONFIGURATION & CUSTOM STYLING
    # ═══════════════════════════════════════════════════════════════
    st.set_page_config(
        page_title="RAG Chatbot | AI-Powered Document Intelligence",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # Custom CSS for stunning visual design
    st.markdown("""
        <style>
        /* Main theme colors and fonts */
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
        
        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
        }
        
        /* Hero section styling */
        .hero-container {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 3rem 2rem;
            border-radius: 20px;
            margin-bottom: 2rem;
            box-shadow: 0 20px 60px rgba(102, 126, 234, 0.3);
            text-align: center;
        }
        
        .hero-title {
            color: white;
            font-size: 3.5rem;
            font-weight: 700;
            margin: 0;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
            letter-spacing: -1px;
        }
        
        .hero-subtitle {
            color: rgba(255, 255, 255, 0.95);
            font-size: 1.3rem;
            font-weight: 300;
            margin-top: 1rem;
            letter-spacing: 0.5px;
        }
        
        .hero-badge {
            display: inline-block;
            background: rgba(255, 255, 255, 0.2);
            backdrop-filter: blur(10px);
            padding: 0.5rem 1.5rem;
            border-radius: 50px;
            color: white;
            font-size: 0.9rem;
            font-weight: 600;
            margin-top: 1rem;
            border: 1px solid rgba(255, 255, 255, 0.3);
        }
        
        /* Sidebar styling */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #f8f9ff 0%, #f0f2ff 100%);
        }
        
        [data-testid="stSidebar"] > div:first-child {
            padding-top: 2rem;
        }
        
        .sidebar-header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 1.5rem;
            border-radius: 15px;
            margin-bottom: 1.5rem;
            text-align: center;
            box-shadow: 0 10px 30px rgba(102, 126, 234, 0.2);
        }
        
        .sidebar-title {
            color: white;
            font-size: 1.4rem;
            font-weight: 700;
            margin: 0;
        }
        
        .sidebar-subtitle {
            color: rgba(255, 255, 255, 0.9);
            font-size: 0.9rem;
            margin-top: 0.5rem;
        }
        
        /* Document cards */
        .doc-card {
            background: white;
            padding: 1rem;
            border-radius: 12px;
            margin: 0.5rem 0;
            border-left: 4px solid #667eea;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.08);
            transition: transform 0.2s, box-shadow 0.2s;
        }
        
        .doc-card:hover {
            transform: translateX(5px);
            box-shadow: 0 6px 20px rgba(102, 126, 234, 0.15);
        }
        
        .doc-name {
            color: #667eea;
            font-weight: 600;
            font-size: 0.95rem;
        }
        
        /* Stats container */
        .stats-container {
            display: flex;
            gap: 1rem;
            margin: 2rem 0;
            flex-wrap: wrap;
        }
        
        .stat-box {
            flex: 1;
            min-width: 200px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 1.5rem;
            border-radius: 15px;
            text-align: center;
            box-shadow: 0 10px 30px rgba(102, 126, 234, 0.2);
        }
        
        .stat-number {
            color: white;
            font-size: 2.5rem;
            font-weight: 700;
            margin: 0;
        }
        
        .stat-label {
            color: rgba(255, 255, 255, 0.9);
            font-size: 0.9rem;
            margin-top: 0.5rem;
            text-transform: uppercase;
            letter-spacing: 1px;
        }
        
        /* Chat message styling */
        .stChatMessage {
            background: white;
            border-radius: 15px;
            padding: 1.5rem;
            margin: 1rem 0;
            box-shadow: 0 4px 15px rgba(0, 0, 0, 0.08);
        }
        
        /* Button styling */
        .stButton > button {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            border-radius: 12px;
            padding: 0.75rem 2rem;
            font-weight: 600;
            font-size: 1rem;
            box-shadow: 0 8px 20px rgba(102, 126, 234, 0.3);
            transition: all 0.3s ease;
            width: 100%;
        }
        
        .stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 12px 30px rgba(102, 126, 234, 0.4);
        }
        
        /* File uploader styling */
        [data-testid="stFileUploader"] {
            background: white;
            border: 2px dashed #667eea;
            border-radius: 15px;
            padding: 2rem;
            text-align: center;
        }
        
        /* Info boxes */
        .info-box {
            background: linear-gradient(135deg, #e0e7ff 0%, #f0f2ff 100%);
            padding: 1.5rem;
            border-radius: 12px;
            border-left: 4px solid #667eea;
            margin: 1rem 0;
        }
        
        .info-title {
            color: #667eea;
            font-weight: 700;
            font-size: 1.1rem;
            margin-bottom: 0.5rem;
        }
        
        .info-text {
            color: #4a5568;
            font-size: 0.95rem;
            line-height: 1.6;
        }
        
        /* Divider styling */
        hr {
            border: none;
            height: 2px;
            background: linear-gradient(90deg, transparent, #667eea, transparent);
            margin: 2rem 0;
        }
        
        /* Empty state */
        .empty-state {
            text-align: center;
            padding: 4rem 2rem;
            background: linear-gradient(135deg, #f8f9ff 0%, #f0f2ff 100%);
            border-radius: 20px;
            margin: 2rem 0;
        }
        
        .empty-state-icon {
            font-size: 4rem;
            margin-bottom: 1rem;
        }
        
        .empty-state-title {
            color: #667eea;
            font-size: 1.8rem;
            font-weight: 700;
            margin-bottom: 0.5rem;
        }
        
        .empty-state-text {
            color: #4a5568;
            font-size: 1.1rem;
        }
        </style>
    """, unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════════════
    # 🎯 HERO SECTION
    # ═══════════════════════════════════════════════════════════════
    st.markdown("""
        <div class="hero-container">
            <h1 class="hero-title">🧠 RAG Chatbot</h1>
            <p class="hero-subtitle">AI-Powered Document Intelligence at Your Fingertips</p>
            <span class="hero-badge">✨ Powered by Google Gemini & FAISS</span>
        </div>
    """, unsafe_allow_html=True)

    # Initialize Gemini client
    client = initiate_gemini_client()

    # Initialize session state
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = VectorStore()
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # ═══════════════════════════════════════════════════════════════
    # 📁 SIDEBAR - DOCUMENT MANAGEMENT
    # ═══════════════════════════════════════════════════════════════
    with st.sidebar:
        st.markdown("""
            <div class="sidebar-header">
                <div class="sidebar-title">📚 Knowledge Base</div>
                <div class="sidebar-subtitle">Upload & manage your documents</div>
            </div>
        """, unsafe_allow_html=True)

        # File uploader with custom styling
        uploaded_files = st.file_uploader(
            "Drop your files here",
            type=["pdf", "docx", "txt", "xlsx"],
            accept_multiple_files=True,
            help="Supported formats: PDF, DOCX, TXT, XLSX"
        )

        st.markdown("<br>", unsafe_allow_html=True)

        # Process button
        if st.button("🚀 Process Documents", use_container_width=True):
            if not uploaded_files:
                st.error("⚠️ Please upload at least one document")
            else:
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                total_files = len(uploaded_files)
                for idx, uploaded_file in enumerate(uploaded_files):
                    status_text.text(f"Processing {uploaded_file.name}...")
                    
                    if uploaded_file.name in st.session_state.vector_store.documents_processed:
                        st.info(f"✓ '{uploaded_file.name}' already loaded")
                        continue

                    documents = extract_documents_from_uploaded_file(uploaded_file)
                    if documents:
                        chunks = chunk_documents(documents)
                        embeddings = get_embeddings(client, chunks, task_type="RETRIEVAL_DOCUMENT")
                        st.session_state.vector_store.add_documents(chunks, embeddings, uploaded_file.name)
                    
                    progress_bar.progress((idx + 1) / total_files)
                
                status_text.text("✨ All documents processed!")
                progress_bar.empty()

        # Display loaded documents
        if st.session_state.vector_store.documents_processed:
            st.markdown("<br><hr>", unsafe_allow_html=True)
            st.markdown("### 📑 Loaded Documents")
            
            for doc_name in st.session_state.vector_store.documents_processed:
                file_ext = doc_name.split('.')[-1].upper()
                icon = {"PDF": "📕", "DOCX": "📘", "TXT": "📄", "XLSX": "📊"}.get(file_ext, "📄")
                st.markdown(f"""
                    <div class="doc-card">
                        <span style="font-size: 1.2rem;">{icon}</span>
                        <span class="doc-name">{doc_name}</span>
                    </div>
                """, unsafe_allow_html=True)
            
            # Stats
            st.markdown("<br>", unsafe_allow_html=True)
            col1, col2 = st.columns(2)
            with col1:
                st.metric("📚 Documents", len(st.session_state.vector_store.documents_processed))
            with col2:
                st.metric("🔢 Chunks", len(st.session_state.vector_store.chunks))
        else:
            st.markdown("""
                <div class="info-box">
                    <div class="info-title">💡 Getting Started</div>
                    <div class="info-text">
                        Upload your documents above and click "Process Documents" to begin chatting with your files.
                    </div>
                </div>
            """, unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════════════
    # 💬 MAIN CHAT INTERFACE
    # ═══════════════════════════════════════════════════════════════
    
    # Display chat messages
    if st.session_state.messages:
        for message in st.session_state.messages:
            with st.chat_message(message["role"], avatar="🧑" if message["role"] == "user" else "🤖"):
                st.markdown(message["content"])
    else:
        # Empty state when no messages
        st.markdown("""
            <div class="empty-state">
                <div class="empty-state-icon">💬</div>
                <div class="empty-state-title">Start a Conversation</div>
                <div class="empty-state-text">Ask me anything about your documents and I'll provide intelligent answers</div>
            </div>
        """, unsafe_allow_html=True)

    # Chat input
    if prompt := st.chat_input("💭 Ask me anything about your documents...", key="chat_input"):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user", avatar="🧑"):
            st.markdown(prompt)

        # Check if documents are loaded
        if not st.session_state.vector_store.documents_processed:
            error_msg = "⚠️ Please upload and process documents first using the sidebar."
            with st.chat_message("assistant", avatar="🤖"):
                st.warning(error_msg)
            st.session_state.messages.append({"role": "assistant", "content": error_msg})
            st.rerun()

        # Generate response
        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("🔍 Searching through your documents..."):
                # Retrieve relevant context
                relevant_chunks = st.session_state.vector_store.search(client, prompt)
                context = "\n\n".join(relevant_chunks)

                # Generate answer using RAG
                rag_prompt = f"""
                You are a helpful assistant. Your task is to answer the user's question based ONLY on the provided context.
                If the context does not contain the information needed to answer the question, state that you cannot find the answer in the provided documents. Do not use any external knowledge.

                CONTEXT:
                ---
                {context}
                ---

                QUESTION:
                {prompt}

                ANSWER:
                """

                model = genai.GenerativeModel('gemini-2.5-pro')
                response = model.generate_content(rag_prompt)
                answer = response.text
                st.markdown(answer)

        # Save assistant response
        st.session_state.messages.append({"role": "assistant", "content": answer})

if __name__ == "__main__":
    main()