# Conversational RAG Chatbot for Web-Scraped Multi-PDF Knowledge Base

**Author**: [Ankit Kumar (Ankitiitk369)](https://github.com/Ankitiitk369)

A conversational GenAI chatbot that combines web-scraped PDF knowledge bases, semantic vector search using **FAISS** and **FastEmbed** (`BAAI/bge-small-en-v1.5`), **LangChain**, and **Groq** (`llama-3.1-8b-instant`) to provide context-aware answers using Retrieval-Augmented Generation (RAG).

---

## 🚀 Key Features

* **Open-Source Local Embeddings**: Built-in CPU vector embeddings via `FastEmbedEmbeddings` (`BAAI/bge-small-en-v1.5`) – 100% free with zero API key dependencies.
* **Fast LLM Generation**: High-speed inference via `ChatGroq` (`llama-3.1-8b-instant`).
* **Conversational Memory**: History-aware question reformulation using `RunnableWithMessageHistory`.
* **Flask Web Interface**: Clean web UI to chat with multi-PDF documents interactively.

---

## 🛠️ Quick Setup & Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/Ankitiitk369/Conversational-RAG-Chatbot-for-Web-Scraped-Multi-Pdf-Knowledge-Base.git
   cd Conversational-RAG-Chatbot-for-Web-Scraped-Multi-Pdf-Knowledge-Base
   ```

2. **Create & activate a virtual environment**:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure Environment Variables**:
   Copy `.env.example` to `.env` and add your free Groq API key (get one instantly at [console.groq.com/keys](https://console.groq.com/keys)):
   ```env
   GROQ_API_KEY=gsk_your_groq_api_key_here
   ```

5. **Run the Application**:
   ```bash
   python app.py
   ```
   Open `http://127.0.0.1:5000` in your web browser!

---

## 📖 Architecture & Workflow

1. **Web Scraping Stage** (`scraping/extract.ipynb`): Scrapes documentation from targeted corporate pages into documents & PDFs stored in `static/`.
2. **Chunking & Vectorization**: Documents are split into 1000-character chunks and embedded into a local FAISS vector index (`faiss_fastembed/`).
3. **Retrieval-Augmented Generation**: User queries are reformulated with past chat context, top matching snippets are retrieved, and passed to Groq Llama 3 for concise answer generation.
