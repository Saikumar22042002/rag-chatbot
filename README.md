# 🧠 RAG Chatbot

AI-Powered Document Intelligence using Google Gemini and FAISS

## ✨ Features

- 📄 Multi-format document support (PDF, DOCX, TXT, XLSX)
- 🔍 Intelligent semantic search using FAISS vector store
- 🤖 Powered by Google Gemini 2.5 Pro
- 💬 Beautiful and intuitive Streamlit UI
- ⚡ Fast document processing and retrieval

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- Google API Key (Gemini)

### Installation

1. Clone the repository:
```bash
git clone <your-repo-url>
cd <your-repo-name>
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Create a `.env` file in the project root:
```
GOOGLE_API_KEY=your_api_key_here
```

### Running the Application

```bash
streamlit run main.py
```

## 📖 Usage

1. Upload your documents using the sidebar
2. Click "Process Documents" to index them
3. Start asking questions about your documents in the chat interface

## 🛠️ Tech Stack

- **Streamlit** - Web interface
- **Google Gemini** - LLM and embeddings
- **FAISS** - Vector similarity search
- **LangChain** - Document processing
- **PyPDF2** - PDF parsing
- **python-docx** - DOCX parsing

## 📝 License

MIT License
