# Amlgo AI – RAG Chatbot with Streaming Responses

## Overview

A Retrieval-Augmented Generation (RAG) chatbot that answers questions from documents such as Privacy Policies, Terms & Conditions, and Legal Contracts. The system uses semantic search, vector embeddings, and an instruction-tuned LLM to provide accurate, context-aware responses.

## Features

* Document upload (PDF, TXT, MD)
* Semantic search using vector embeddings
* Real-time streaming responses
* Source citation display
* Multiple LLM options (Mistral, Zephyr, Phi-2)
* Chat reset functionality
* Local processing

## Tech Stack

* **LLM:** Mistral-7B-Instruct / Zephyr / Phi-2
* **Embeddings:** BAAI/bge-small-en-v1.5
* **Vector Database:** ChromaDB
* **Frameworks:** LangChain, Streamlit, Sentence Transformers

## Project Structure

```text
├── app.py
├── document_processor.py
├── retriever.py
├── generator.py
├── rag_pipeline.py
├── fine_tune.py
├── data/
├── chunks/
├── vectordb/
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Run Application

```bash
streamlit run app.py
```

Open: `http://localhost:8501`

## RAG Workflow

```text
Document → Chunking → Embeddings → ChromaDB
          ↓
User Query → Retrieval → Prompt → LLM → Streaming Answer
```

## Example Questions

* What information is collected from users?
* How is user data stored?
* What are the main terms and conditions?
* How are disputes resolved?

## Limitations

* Retrieval quality depends on chunking strategy.
* Small models may occasionally miss context.
* Large documents increase indexing time.

## Demo

Add screenshots and demo video link here.

## License

Developed as part of the Amlgo Labs Junior AI Engineer Assessment.
