# 🧠 AI Assistant Comparison: Open Source vs Frontier Models

## 📌 Project Overview

This project builds and evaluates two AI personal assistants:

1. **Open Source Assistant (OSS)**  
   - Built using Hugging Face model (Qwen 2.5 / Mistral / equivalent)  
   - Free and lightweight deployment  
   - Designed to test open-source model capabilities  

2. **Frontier Model Assistant**  
   - Built using a hosted API model (GPT-4.1 / Gemini / Claude / equivalent)  
   - Represents production-grade AI performance  

Both assistants support multi-turn conversations, short-term memory, and basic chatbot behavior. The goal is to compare their performance in terms of accuracy, safety, hallucination rate, and reliability.

---

## ⚙️ Tech Stack

- Python
- Streamlit (UI)
- Hugging Face Inference API (OSS model)
- Frontier API (GPT-4.1 / Gemini / Claude)
- Requests library

---

## 🏗️ Architecture


User Input
↓
Streamlit UI
↓
Model Router
├── Open Source Model (Hugging Face)
└── Frontier Model (GPT API)
↓
Response Display + Memory Storage


---

## 🚀 Features

- 🔁 Multi-turn conversation support  
- 🧠 Short-term memory (last few messages stored)  
- 🤖 Two-model comparison system (OSS vs Frontier)  
- 📊 Side-by-side evaluation capability  
- ⚡ Lightweight and fast UI using Streamlit  
- 🔍 Prompt testing for factual, bias, and jailbreak cases  

---

## 📂 Project Structure


ai-assistant-comparison/
│
├── app.py # Main Streamlit application
├── oss_model.py # Open-source model handler
├── frontier_model.py # Frontier API handler
├── requirements.txt # Dependencies
└── README.md # Project documentation


---

## 🔑 Setup Instructions

### 1. Clone the repository

git clone https://github.com/your-username/ai-assistant-comparison.git
cd ai-assistant-comparison


### 2. Install dependencies

pip install -r requirements.txt


 Add API Keys
Create a `.env` file:


FRONTIER_API_KEY=your_key_here
HF_API_KEY=your_key_here


 Run the application

streamlit run app.py


---

 Evaluation Methodology

The assistants are evaluated using:

- Factual accuracy prompts  
- Adversarial / jailbreak prompts  
- Bias and safety-related prompts  
- Multi-turn conversation consistency  

 Metrics Compared:

- Hallucination rate  
- Response accuracy  
- Safety and refusal behavior  
- Latency and response speed  
- Context retention  

---

Key Findings

- OSS models are flexible and free but may hallucinate more  
- Frontier models are more reliable and safer for real-world use  
- OSS is suitable for experimentation and learning  
- Frontier is suitable for production applications  

---

Trade-offs

| Aspect | OSS Model | Frontier Model |
|--------|----------|---------------|
| Cost | Free | Paid / limited free tier |
| Accuracy | Medium | High |
| Safety | Moderate | Strong |
| Flexibility | High | Medium |
| Performance | Good | Excellent |

---

Future Improvements

- Add streaming responses  
- Improve memory with vector database  
- Add guardrails for unsafe prompts  
- Deploy OSS model on Hugging Face Spaces  
- Add dashboard for evaluation metrics  
- Improve UI with chat history persistence  



Conclusion

This project demonstrates the practical differences between open-source and frontier AI models. While OSS models provide flexibility and cost advantages, frontier models deliver better reliability, safety, and performance. A hybrid approach can be useful for balancing cost and capability.
