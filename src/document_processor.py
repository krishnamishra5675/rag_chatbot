import re
import os
from typing import List
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.utils import embedding_functions

class TextDocumentHandler:
    def __init__(self, embedding_model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize document handler with embedding model
        """
        self.embedding_model = SentenceTransformer(embedding_model_name)
        self.chunk_splitter = RecursiveCharacterTextSplitter(
            chunk_size=300,
            chunk_overlap=50,
            length_function=len,
            separators=["\n\n", "\n", ".", "!", "?", ",", " ", ""]
        )
    
    def sanitize_text(self, raw_text: str) -> str:
        """
        Clean and preprocess raw text
        """
        # Remove page numbers and footer markers
        raw_text = re.sub(r'Page \d+ of \d+', '', raw_text)
        raw_text = re.sub(r'\n\s*\n', '\n\n', raw_text)
        
        # Remove special characters and normalize whitespace
        raw_text = re.sub(r'[^\w\s\.\,\!\?\-\'\"]', ' ', raw_text)
        raw_text = re.sub(r'\s+', ' ', raw_text)
        
        return raw_text.strip()
    
    def extract_file_content(self, file_location: str) -> str:
        """
        Extract text from various file formats
        """
        if file_location.endswith('.pdf'):
            try:
                from pypdf import PdfReader
                pdf_reader = PdfReader(file_location)
                extracted_text = ""
                for page in pdf_reader.pages:
                    extracted_text += page.extract_text()
                return extracted_text
            except:
                return f"Unable to extract text from PDF: {file_location}"
        else:
            # Handle TXT or Markdown files
            with open(file_location, 'r', encoding='utf-8') as file_handle:
                return file_handle.read()
    
    def split_into_pieces(self, document_path: str) -> List[str]:
        """
        Read document and divide into smaller chunks
        """
        # Extract text based on file extension
        raw_document_text = self.extract_file_content(document_path)
        
        # Clean the extracted text
        cleaned_document = self.sanitize_text(raw_document_text)
        
        # Generate text chunks
        text_pieces = self.chunk_splitter.split_text(cleaned_document)
        
        # Filter chunks by size constraints
        valid_chunks = [chunk for chunk in text_pieces if 100 <= len(chunk) <= 300]
        
        # Add source attribution to each chunk
        source_filename = os.path.basename(document_path)
        attributed_chunks = [f"[Source: {source_filename}]\n{chunk}" for chunk in valid_chunks]
        
        # Save chunks to disk for reference
        os.makedirs('chunks', exist_ok=True)
        with open(f'chunks/{source_filename}_chunks.txt', 'w', encoding='utf-8') as output_file:
            for idx, chunk in enumerate(attributed_chunks):
                output_file.write(f"--- CHUNK {idx} from {source_filename} ---\n{chunk}\n\n")
        
        return attributed_chunks
    
    def build_vector_store(self, text_chunks: List[str], storage_path: str = "vectordb"):
        """
        Create vector database from text chunks
        """
        # Setup Chroma persistent client
        chroma_client = chromadb.PersistentClient(path=storage_path)
        
        collection_name = "rag_documents"
        
        # Remove existing collection if present
        try:
            chroma_client.delete_collection(collection_name)
        except:
            pass
        
        # Create new collection
        vector_collection = chroma_client.create_collection(
            name=collection_name,
            embedding_function=embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name="all-MiniLM-L6-v2"
            )
        )
        
        # Add chunks in batches
        batch_limit = 100
        for start_idx in range(0, len(text_chunks), batch_limit):
            end_idx = min(start_idx + batch_limit, len(text_chunks))
            batch_items = text_chunks[start_idx:end_idx]
            batch_identifiers = [f"chunk_{j}" for j in range(start_idx, start_idx + len(batch_items))]
            
            vector_collection.add(
                documents=batch_items,
                ids=batch_identifiers
            )
        
        return vector_collection
    
    def retrieve_vector_store(self, storage_path: str = "vectordb"):
        """
        Load existing vector database from disk
        """
        chroma_client = chromadb.PersistentClient(path=storage_path)
        existing_collection = chroma_client.get_collection("rag_documents")
        return existing_collection
    
    def append_to_vector_store(self, new_chunks: List[str], existing_collection):
        """
        Add new document chunks to an existing vector database
        """
        current_entry_count = existing_collection.count()
        
        # Insert new chunks in batches
        batch_limit = 100
        for start_idx in range(0, len(new_chunks), batch_limit):
            end_idx = min(start_idx + batch_limit, len(new_chunks))
            batch_items = new_chunks[start_idx:end_idx]
            batch_identifiers = [f"chunk_{current_entry_count + j}" for j in range(start_idx, start_idx + len(batch_items))]
            
            existing_collection.add(
                documents=batch_items,
                ids=batch_identifiers
            )
        
        return existing_collection