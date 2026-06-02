from typing import Generator
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline, BitsAndBytesConfig
from peft import PeftModel, PeftConfig
import re

class ResponseGenerator:
    def __init__(self, model_name: str = "HuggingFaceH4/zephyr-7b-beta", use_finetuned: bool = False, finetuned_path: str = None):
        """
        Real LLM generator with fine-tuning support
        """
        self.model_name = model_name
        self.use_finetuned = use_finetuned
        
        # Quantization config for 4-bit (saves memory)
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True
        )
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load model
        if use_finetuned and finetuned_path:
            # Load fine-tuned model
            self.model = AutoModelForCausalLM.from_pretrained(
                finetuned_path,
                quantization_config=bnb_config,
                device_map="auto",
                trust_remote_code=True
            )
        else:
            # Load base model
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                quantization_config=bnb_config,
                device_map="auto",
                trust_remote_code=True
            )
        
        self.model.eval()
    
    def build_prompt(self, user_question: str, document_context: str) -> str:
        """Create prompt with context and question using instruction format"""
        
        # Zephyr/Mistral instruction format
        prompt = f"""<|system|>
You are a helpful AI assistant that answers questions based ONLY on the provided document context. 
Do not make up information. If the answer is not in the context, say "I cannot find this information in the document."
Always cite the relevant source information.</s>
<|user|>
Context from document:
{document_context}

Question: {user_question}

Please answer based only on the context above.</s>
<|assistant|>"""
        
        return prompt
    
    def stream_response(self, user_question: str, document_context: str) -> Generator[str, None, None]:
        """Generate streaming response using real LLM"""
        
        if not document_context or len(document_context.strip()) < 50:
            yield "No document content found. Please upload a document first."
            return
        
        # Build prompt
        prompt = self.build_prompt(user_question, document_context)
        
        # Tokenize
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096).to(self.model.device)
        
        # Generate with streaming
        with torch.no_grad():
            streamer = self.tokenizer.stream()
            
            generation_kwargs = dict(
                inputs.input_ids,
                max_new_tokens=512,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
                streamer=streamer
            )
            
            # Generate tokens
            for token in self.model.generate(**generation_kwargs):
                decoded = self.tokenizer.decode(token[0], skip_special_tokens=False)
                yield decoded
    
    def generate_answer(self, user_question: str, document_context: str) -> str:
        """Generate complete answer (non-streaming)"""
        full_response = ""
        for token in self.stream_response(user_question, document_context):
            full_response += token
        return full_response