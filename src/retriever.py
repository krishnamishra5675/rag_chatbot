from typing import List, Tuple, Dict
import chromadb

class DocumentSearcher:
    def __init__(self, vector_collection: chromadb.Collection, max_results: int = 3):
        """
        Set up searcher with vector database collection
        """
        self.vector_collection = vector_collection
        self.max_results = max_results
    
    def search(self, user_query: str) -> List[Tuple[str, float]]:
        """
        Find relevant document pieces for a given query
        """
        search_results = self.vector_collection.query(
            query_texts=[user_query],
            n_results=self.max_results
        )
        
        relevant_pieces = []
        if search_results['documents'] and search_results['distances']:
            for document, distance_score in zip(search_results['documents'][0], search_results['distances'][0]):
                relevant_pieces.append((document, distance_score))
        
        return relevant_pieces
    
    def build_context(self, relevant_pieces: List[Tuple[str, float]]) -> str:
        """
        Convert retrieved pieces into a formatted context string
        """
        context_segments = []
        for idx, (piece, similarity_score) in enumerate(relevant_pieces, 1):
            relevance_score = 1 - similarity_score
            context_segments.append(f"[Source {idx} (relevance: {relevance_score:.3f})]\n{piece}")
        
        return "\n\n".join(context_segments)