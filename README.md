# 📄 Doc AI – AI-Powered Document Assistant

An AI-powered PDF Document Assistant built using Python and Retrieval-Augmented Generation (RAG). It allows users to upload PDF documents and ask questions to receive context-based answers.

## 🚀 Features

- Upload and process PDF documents.
- Extract text from PDF files.
- Split extracted text into smaller chunks.
- Generate text embeddings using Sentence Transformers.
- Store and retrieve document embeddings using ChromaDB.
- Perform semantic search to find relevant information.
- Generate answers using a locally running LLM through Ollama.
- Display relevant retrieved content and page references.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Backend programming |
| Streamlit | User interface |
| PyMuPDF | PDF text extraction |
| Sentence Transformers | Text embedding generation |
| all-MiniLM-L6-v2 | Embedding model |
| ChromaDB | Vector database |
| Ollama | Local LLM runtime |
| RAG | Retrieval and generation architecture |

## ⚙️ How It Works

1. Upload a PDF document.
2. Extract text using PyMuPDF.
3. Split the extracted text into smaller chunks.
4. Convert text chunks into vector embeddings.
5. Store embeddings in ChromaDB.
6. Accept a question from the user.
7. Retrieve relevant chunks using semantic search.
8. Pass the retrieved context to the LLM through Ollama.
9. Generate and display the answer.

## 💻 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/lishanthraja-r/Doc-AI.git
cd Doc-AI
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Set up Ollama

Install Ollama and download a compatible local language model. Make sure the Ollama service is running and the model used by the application is available.

### 6. Run the application

```bash
streamlit run app.py
```

## 🎯 Project Objective

To build a document-based AI assistant that helps users retrieve information from PDF documents and obtain answers using semantic search and Large Language Models.

## 👨‍💻 Developer

**Lishanth Raja R**

GitHub: [lishanthraja-r](https://github.com/lishanthraja-r)

## 📌 Project Status

Developed as an AI-powered document question-answering application using RAG architecture.
