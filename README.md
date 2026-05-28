# 🤖 Local Knowledge AI Assistant (RAG System)

An advanced, hybrid **Retrieval-Augmented Generation (RAG)** application built as an Object-Oriented Programming (OOP) project. This assistant enables users to search and chat with their local unstructured data (`.txt` and `.pdf` files) in real-time.

---

## 🎯 Key Features

* **Hybrid Architecture:** Local CPU vector processing combined with Cloud LLM generation.
* **100% Secure & Private:** Data vectorization happens locally on your machine.
* **Smart Context Retrieval:** Uses mathematical **Cosine Similarity** to find the exact text answers.
* **Strict Guardrails:** The AI answers *only* based on your files, avoiding hallucinations.

---

## 🏗️ System Workflow

| Step | Component | Description |
| :--- | :--- | :--- |
| **1. Ingestion** | `pypdf` & Built-in File Reader | Scans the `documents/` folder and extracts raw text from PDFs and TXT files. |
| **2. Chunking** | Custom Algorithm | Splits large texts into 1000-character chunks with a 200-character overlap. |
| **3. Embedding** | `sentence-transformers` | Converts text chunks into mathematical vectors locally using `all-MiniLM-L6-v2`. |
| **4. Matching** | `numpy` | Computes Cosine Similarity between user query and text vectors to fetch Top 3 matches. |
| **5. Generation**| `google-genai` & Gemini 2.5 | Generates the final natural language response based strictly on the retrieved context. |

---

## 🚀 Installation & Setup

### 📋 Prerequisites
* Python 3.10 or higher installed.
* A Gemini API Key from [Google AI Studio](https://aistudio.google.com/).

### 🛠️ Step-by-Step Guide

1. **Open the project directory** in your terminal.

2. **Initialize and activate the virtual environment:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate  # Windows: .venv\Scripts\activate