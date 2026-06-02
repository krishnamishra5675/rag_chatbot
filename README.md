markdown
# Amlgo AI - Document Assistant

Chat with your documents using AI-powered RAG (Retrieval-Augmented Generation).

## Features

- Upload PDF, TXT, or MD files
- Ask questions and get streaming answers
- Real-time responses with source citations
- Sample document included for testing
- Model selection (Phi-2, Zephyr, Mistral)
- Fine-tuning support for custom documents

## Installation

```bash
pip install -r requirements.txt
Run the App
bash
streamlit run app.py
Then open http://localhost:8501

How to Use
Select a model from sidebar (Phi-2 recommended for low memory)

Load a document (sample or upload your own)

Ask questions in the chat box

View answers with source references

Project Structure
text
├── app.py                    # Main application
├── fine_tune.py             # Fine-tuning script
├── document_processor.py    # Document loading & chunking
├── retriever.py             # Vector search
├── generator.py             # LLM response generation
├── rag_pipeline.py          # RAG orchestration
├── requirements.txt         # Dependencies
├── data/                    # Uploaded documents
├── vectordb/                # Vector database
└── finetuned_model/         # Fine-tuned model (optional)
Requirements
Python 3.8+

4GB RAM minimum (8GB recommended)

GPU optional (CPU works but slower)

Example Questions
What are the main terms?

Summarize the key points

What is the privacy policy?

How are disputes resolved?

Fine-Tuning (Optional)
To fine-tune the model on your document:

bash
python fine_tune.py
Then enable "Use Fine-tuned Model" in the sidebar.

Notes
Documents are processed locally

No data sent to external servers

Supports TXT, PDF, and MD files