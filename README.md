# RAG Chatbot with Long-Term Memory

This project is an AI chatbot using:
- Retrieval-Augmented Generation (RAG)
- FAISS vector store
- OpenAI / HuggingFace LLM
- Long-term memory stored in JSON

## Features
- Upload documents
- Ask questions based on document knowledge
- Persistent memory
- Conversational context

## Quickstart
1. Install dependencies: `pip install -r requirements.txt`
2. Add your OpenAI API key to environment variable `OPENAI_API_KEY` or edit `app.py`.
3. Run: `python app.py`

## Contents
- `app.py` : main chat loop + LLM calls (placeholder API key)
- `memory.py` : simple JSON long-term memory
- `vectorstore.py` : FAISS-backed vector store using sentence-transformers
- `documents/` : sample document folder

## Notes
This repo is intended as a starter. Replace the LLM call in `app.py` with your provider or local model.
