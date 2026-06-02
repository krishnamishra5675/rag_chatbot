"""
Fine-tuning script for Zephyr/Mistral/Phi-2 on custom document
Run: python fine_tune.py
"""

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType
from datasets import Dataset
import re
import os

class FineTuner:
    def __init__(self, base_model: str = "microsoft/phi-2", output_dir: str = "./finetuned_model"):
        """Initialize fine-tuner with model"""
        self.base_model = base_model
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # 4-bit quantization for memory efficiency
        self.bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True
        )
        
        print(f"Loading model: {base_model}")
        
        # Load model
        self.model = AutoModelForCausalLM.from_pretrained(
            base_model,
            quantization_config=self.bnb_config,
            device_map="auto",
            trust_remote_code=True,
            use_cache=False
        )
        
        # Prepare for training
        self.model = prepare_model_for_kbit_training(self.model)
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"
        
        # LoRA config
        self.lora_config = LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            lora_dropout=0.1,
            bias="none",
            task_type=TaskType.CAUSAL_LM
        )
        
        self.model = get_peft_model(self.model, self.lora_config)
        self.model.print_trainable_parameters()
    
    def create_dataset(self, qa_pairs: list, document_text: str) -> Dataset:
        """Create training dataset from Q&A pairs"""
        prompts = []
        
        for qa in qa_pairs:
            # Find relevant context
            context = self._get_context(document_text, qa["question"])
            
            # Create prompt
            prompt = f"""<|system|>
You are a helpful assistant. Answer based only on the context.</s>
<|user|>
Context: {context}

Question: {qa["question"]}</s>
<|assistant|>
{qa["answer"]}</s>"""
            
            prompts.append(prompt)
        
        # Tokenize
        def tokenize(examples):
            return self.tokenizer(
                examples["text"],
                truncation=True,
                padding="max_length",
                max_length=512
            )
        
        dataset = Dataset.from_dict({"text": prompts})
        dataset = dataset.map(tokenize, batched=True, remove_columns=["text"])
        
        return dataset
    
    def _get_context(self, document: str, question: str, max_chars: int = 500) -> str:
        """Extract relevant context for question"""
        question_lower = question.lower()
        sentences = re.split(r'[.!?]+', document)
        
        scored = []
        for sent in sentences:
            sent = sent.strip()
            if len(sent) < 20:
                continue
            
            score = sum(1 for word in question_lower.split() if word in sent.lower())
            if score > 0:
                scored.append((score, sent))
        
        scored.sort(reverse=True, key=lambda x: x[0])
        context = ". ".join([s for _, s in scored[:3]])
        
        return context[:max_chars] if context else document[:max_chars]
    
    def train(self, train_dataset, val_dataset=None, epochs=3):
        """Train the model"""
        args = TrainingArguments(
            output_dir=self.output_dir,
            num_train_epochs=epochs,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            warmup_steps=50,
            logging_steps=10,
            save_steps=100,
            learning_rate=2e-4,
            fp16=True,
            report_to="none",
            gradient_checkpointing=True,
            optim="paged_adamw_8bit"
        )
        
        trainer = Trainer(
            model=self.model,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            data_collator=DataCollatorForLanguageModeling(tokenizer=self.tokenizer, mlm=False)
        )
        
        print("Starting fine-tuning...")
        trainer.train()
        
        # Save model
        self.model.save_pretrained(self.output_dir)
        self.tokenizer.save_pretrained(self.output_dir)
        print(f"Model saved to {self.output_dir}")


if __name__ == "__main__":
    # Load document
    with open("data/sample_document.txt", "r", encoding="utf-8") as f:
        doc_text = f.read()
    
    # Define Q&A pairs for your document
    qa_pairs = [
        {
            "question": "What are the main terms and conditions?",
            "answer": "The terms include acceptance of terms, user responsibilities, privacy policy, data protection, dispute resolution through arbitration, and termination rights."
        },
        {
            "question": "How is user data protected?",
            "answer": "All user data is encrypted using industry-standard protocols to prevent unauthorized access."
        },
        {
            "question": "What happens if terms are violated?",
            "answer": "Amlgo Labs reserves the right to terminate access for violation of the terms."
        },
        {
            "question": "How are disputes resolved?",
            "answer": "Disputes are resolved through binding arbitration rather than in court."
        },
        {
            "question": "What personal information is collected?",
            "answer": "Amlgo Labs collects personal information including name, email, and usage data."
        },
        {
            "question": "Does Amlgo Labs sell personal information?",
            "answer": "No, Amlgo Labs does not sell your personal information."
        },
        {
            "question": "What are user responsibilities?",
            "answer": "Users must provide accurate information and maintain account confidentiality."
        },
        {
            "question": "What is the privacy policy about?",
            "answer": "The privacy policy states that personal information is collected but not sold, and data is protected."
        }
    ]
    
    # Initialize fine-tuner (use phi-2 for lower memory, zephyr for better quality)
    finetuner = FineTuner(
        base_model="microsoft/phi-2",  # Use "HuggingFaceH4/zephyr-7b-beta" for better results
        output_dir="./finetuned_model"
    )
    
    # Create dataset
    dataset = finetuner.create_dataset(qa_pairs, doc_text)
    
    # Split train/val
    split = dataset.train_test_split(test_size=0.1)
    
    # Train
    finetuner.train(split["train"], split["test"], epochs=3)
    
    print("Fine-tuning complete! Model saved to ./finetuned_model")