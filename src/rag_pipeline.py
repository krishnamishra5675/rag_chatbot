from src.retriever import DocumentSearcher
from src.generator import ResponseGenerator
from typing import List, Tuple, Generator as GenType
import re
import os

class RAGProcessor:
    def __init__(self, searcher: DocumentSearcher, llm: ResponseGenerator):
        self.searcher = searcher
        self.llm = llm
    
    def stream_query_response(self, user_input: str) -> GenType[Tuple[str, List[Tuple[str, float]]], None, None]:
        """Handle query processing with streaming output using real LLM"""
        
        # Get relevant document sections
        matched_chunks = self.searcher.search(user_input)
        
        if not matched_chunks:
            yield "No relevant information found in the document.", []
            return
        
        # Prepare context by cleaning and combining chunks
        context_segments = []
        for idx, (chunk_text, relevance_score) in enumerate(matched_chunks, 1):
            # Strip source prefix for cleaner LLM input
            cleaned_chunk = re.sub(r'\[Source:.*?\]\n', '', chunk_text)
            context_segments.append(f"Section {idx}: {cleaned_chunk[:500]}")
        
        combined_context = "\n\n".join(context_segments)
        
        # Stream the generated response from real LLM
        full_response = ""
        for token in self.llm.stream_response(user_input, combined_context):
            full_response += token
            yield token, matched_chunks