# 🤖 AI-Powered Job Description Chatbot using RAG

A Retrieval-Augmented Generation (RAG) based chatbot that allows users to upload a PDF and ask questions about its content.

## 🚀 Features

- Upload PDF documents
- Ask questions about the uploaded PDF
- Retrieve relevant information using ChromaDB
- Generate context-based answers using Llama 3.2
- Maintain chat history during the session
- Simple and interactive Streamlit interface

## 🛠️ Technologies Used

- Python
- Streamlit
- LangChain
- Ollama
- Llama 3.2
- nomic-embed-text
- ChromaDB

## ⚙️ How It Works

1. User uploads a PDF.
2. The PDF is loaded using PyPDFLoader.
3. The document is split into smaller chunks.
4. Embeddings are generated using `nomic-embed-text`.
5. The embeddings are stored in ChromaDB.
6. When the user asks a question, relevant chunks are retrieved.
7. The retrieved context and question are sent to Llama 3.2.
8. The chatbot generates an answer based only on the PDF content.

## 📂 Project Structure

```text
rag_chatbot/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│
├── chroma_db/
│
└── venv/