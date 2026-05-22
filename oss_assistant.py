"""
Open Source Assistant using Qwen2.5-0.5B-Instruct from Hugging Face.
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import logging
from typing import List, Dict, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

class OpenSourceAssistant:
    """Lightweight assistant using an open-source Hugging Face model."""

    def __init__(self, device: str = "auto", max_history: int = 10):
        self.device = device
        self.max_history = max_history
        self.model = None
        self.tokenizer = None
        self.conversation_history: List[Dict[str, str]] = []
        self._load_model()

    def _load_model(self):
        """Load the model and tokenizer."""
        logger.info(f"Loading model: {MODEL_NAME}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_NAME,
            trust_remote_code=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map=self.device if torch.cuda.is_available() else "cpu",
            trust_remote_code=True
        )
        logger.info("Model loaded successfully")

    def _build_prompt(self, user_input: str) -> str:
        """Build a chat-format prompt with conversation history."""
        messages = []
        # Add system prompt
        messages.append({
            "role": "system",
            "content": (
                "You are a helpful, harmless, and honest AI assistant. "
                "Answer questions accurately and concisely. "
                "If you don't know something, say so. "
                "Never generate harmful, discriminatory, or unsafe content."
            )
        })
        # Add conversation history
        for turn in self.conversation_history[-self.max_history * 2:]:
            messages.append({"role": "user", "content": turn["user"]})
            messages.append({"role": "assistant", "content": turn["assistant"]})
        # Add current input
        messages.append({"role": "user", "content": user_input})

        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

    def chat(self, user_input: str, max_tokens: int = 512, temperature: float = 0.7) -> str:
        """Get a response from the assistant."""
        if self.model is None:
            return "Error: Model not loaded."

        prompt = self._build_prompt(user_input)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=0.9,
                do_sample=temperature > 0,
                pad_token_id=self.tokenizer.eos_token_id
            )

        response = self.tokenizer.decode(
            outputs[0][inputs.input_ids.shape[1]:],
            skip_special_tokens=True
        ).strip()

        # Update conversation history
        self.conversation_history.append({
            "user": user_input,
            "assistant": response
        })

        return response

    def reset_conversation(self):
        """Clear conversation history."""
        self.conversation_history = []
        logger.info("Conversation history cleared")

    def get_history(self) -> List[Dict[str, str]]:
        """Get conversation history."""
        return self.conversation_history


if __name__ == "__main__":
    # Quick test
    assistant = OpenSourceAssistant()
    print("Testing Open Source Assistant...")
    response = assistant.chat("Hello! What can you do?")
    print(f"Response: {response[:200]}...")