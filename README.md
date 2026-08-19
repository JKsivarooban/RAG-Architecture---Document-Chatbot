# 📚 RAG Architecture – Document Chatbot

A basic Retrieval-Augmented Generation (RAG) system that allows users to ask questions from PDF documents. The project demonstrates how documents are processed, converted into embeddings, stored in a vector database, and retrieved to provide relevant context for an LLM.

## 🚀 How It Works

The system follows this pipeline:

PDF
↓
Text Extraction
↓
Chunking
↓
Overlapping Chunks
↓
Hugging Face Embeddings
↓
ChromaDB
↓
User Question
↓
Question Embedding
↓
Similarity Search
↓
Top-K Relevant Chunks
↓
Gemini
↓
Final Answer

## ✨ Features

- PDF text extraction
- Text chunking
- 500-character chunks
- 100-character overlap
- Hugging Face embedding model
- 384-dimensional vector embeddings
- ChromaDB vector database
- Semantic similarity search
- Top-K retrieval (K = 3)
- Page and chunk metadata
- Gemini-based answer generation

## 🧠 Chunking

The extracted PDF text is divided into smaller chunks of 500 characters.

A 100-character overlap is maintained between consecutive chunks.

This helps preserve context when important information is located near the boundary between two chunks.

Example:

Chunk 1 → 500 characters
Chunk 2 → starts with the last 100 characters of Chunk 1

## 🔢 Embeddings

Each document chunk is converted into a numerical vector using the Hugging Face:

`sentence-transformers/all-MiniLM-L6-v2`

The model produces a 384-dimensional embedding for each chunk.

The user's question is also converted into the same vector space so that semantic similarity can be calculated.

## 🗄️ Vector Database

The generated embeddings are stored in ChromaDB along with metadata such as:

- Chunk number
- Page number
- Original text

When a user asks a question, ChromaDB searches for the most semantically similar chunks.

## 🔎 Retrieval

The system retrieves the top 3 most relevant chunks for each question.

Example:

Rank 1 → Chunk 82 → Page 19
Rank 2 → Chunk 90 → Page 20
Rank 3 → Chunk 72 → Page 18

These retrieved chunks are then provided as context to Gemini.

## 🤖 Generation

Gemini receives:

- User question
- Retrieved document context

It then generates an answer based on the information retrieved from the PDF.

This reduces the need for the model to rely only on its general knowledge.

## 🛠️ Technologies

- Python
- PyMuPDF
- Hugging Face Sentence Transformers
- ChromaDB
- Google Gemini
- python-dotenv

## 📂 Project Structure

```text
RAG-Architecture---Document-Chatbot/
│
├── documents/
│   └── sample.pdf
│
├── chroma_db/
│
├── main.py
├── ingest.py
├── embedding.py
├── rag.py
├── requirements.txt
├── .gitignore
└── README.md
