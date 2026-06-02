from typing import Generator
import re

class ResponseGenerator:
    """Lightweight generator that uses document context directly"""
    
    def __init__(self, model_name: str = "simple", use_finetuned: bool = False, finetuned_path: str = None):
        self.model_name = "simple"
    
    def stream_response(self, user_question: str, document_context: str) -> Generator[str, None, None]:
        """Generate response by extracting answers from context"""
        
        if not document_context or len(document_context.strip()) < 50:
            yield "No document content found. Please upload a document first."
            return
        
        # Extract answer from context
        answer = self._extract_answer(user_question, document_context)
        
        # Stream word by word
        for word in answer.split():
            yield word + " "
    
    def _extract_answer(self, question: str, context: str) -> str:
        """Extract relevant answer from context"""
        question_lower = question.lower()
        
        # Split into sentences
        sentences = re.split(r'[.!?]+', context)
        
        # Score each sentence
        scored = []
        for sent in sentences:
            sent = sent.strip()
            if len(sent) < 20:
                continue
            
            score = 0
            for word in question_lower.split():
                if len(word) > 2 and word in sent.lower():
                    score += 1
            
            if score > 0:
                scored.append((score, sent))
        
        # Get best match
        if scored:
            scored.sort(reverse=True, key=lambda x: x[0])
            return f"Based on the document: {scored[0][1]}."
        
        # Fallback
        return f"Based on the document: {context[:300]}..."