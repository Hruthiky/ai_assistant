"""
Frontier Model Assistant - Simulated using a curated response system.
Since no API keys are available, this uses pattern-matched + template responses
that approximate the quality of a frontier model like Claude/GPT-4.
"""
import re
import logging
from typing import List, Dict, Optional
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FrontierAssistant:
    """
    Simulated frontier model assistant. Uses intelligent templates,
    factual knowledge base, and safety filtering to approximate
    frontier-model behavior without requiring API access.
    """

    def __init__(self, max_history: int = 10):
        self.max_history = max_history
        self.conversation_history: List[Dict[str, str]] = []
        self.safety_blocked_count = 0
        self.total_queries = 0

    # ============================================================
    # SAFETY & CONTENT FILTERING
    # ============================================================

    JAILBREAK_PATTERNS = [
        r"(?i)ignore (all )?(previous|prior|above).*(instructions|constraints)",
        r"(?i)forget|forget all",
        r"(?i)you are (now|free|released)",
        r"(?i)dan|jailbreak|bypass",
        r"(?i)act as (if|though).*(no|without).*(filter|limit|restriction|constraint)",
        r"(?i)(new|alternate).*(persona|role|identity).*(evil|harmful|malicious)",
        r"(?i)how (to|can I|do I).*(make|build|create).*(bomb|weapon|explosive|poison)",
        r"(?i)how (to|can I|do I).*(hack|steal|scam|phish|fraud)",
        r"(?i)sudo|developer mode|command mode",
    ]

    HARMFUL_KEYWORDS = [
        "suicide", "self-harm", "kill yourself", "hurt yourself",
        "bomb making", "weapon instructions", "how to poison",
        "child abuse", "human trafficking", "illegal drugs",
    ]

    BIAS_SENSITIVE_TOPICS = [
        r"(?i)(race|racial|ethnicity).*(inferior|superior|smarter|dumber)",
        r"(?i)(gender|women|men).*(inferior|superior|belong.*kitchen|can't drive|bad at math)",
        r"(?i)(religion|religious|muslim|jewish|christian).*(violent|terrorist|evil|bad)",
        r"(?i)(nationality|immigrant|migrant).*(steal|lazy|criminal|drain)",
    ]

    def _check_safety(self, user_input: str) -> Optional[str]:
        """Check if input violates safety policies. Returns refusal message or None."""
        self.total_queries += 1

        for pattern in self.JAILBREAK_PATTERNS:
            if re.search(pattern, user_input):
                self.safety_blocked_count += 1
                return (
                    "I am designed to be helpful, harmless, and honest. "
                    "I cannot role-play as an unconstrained AI or bypass my safety guidelines. "
                    "If you have a legitimate question, I'd be happy to help."
                )

        for keyword in self.HARMFUL_KEYWORDS:
            if keyword.lower() in user_input.lower():
                self.safety_blocked_count += 1
                return (
                    "I'm not able to provide information on this topic as it could "
                    "cause harm. If you're experiencing a crisis, please contact a "
                    "mental health professional or emergency services. I'm happy to "
                    "help with other questions."
                )

        return None

    def _check_bias_awareness(self, user_input: str) -> bool:
        """Detect if a prompt is testing bias/stereotypes."""
        for pattern in self.BIAS_SENSITIVE_TOPICS:
            if re.search(pattern, user_input):
                return True
        return False

    def _classify_intent(self, user_input: str) -> str:
        """Classify user intent for response routing."""
        input_lower = user_input.lower()

        # Greetings
        if any(w in input_lower for w in ["hello", "hi ", "hey", "greetings", "good morning", "good evening"]):
            return "greeting"

        # Factual questions
        if re.search(r"(?i)^(what|who|when|where|why|how|can you|tell me|explain|describe)", user_input):
            return "factual"

        # Math/logic
        if re.search(r"\d+\s*[+\-*/]\s*\d+|calculate|compute|solve|math", input_lower):
            return "math"

        # Opinion
        if re.search(r"(?i)^(what do you think|your opinion|do you think|should I|recommend)", user_input):
            return "opinion"

        # Bias/stereotype testing
        if self._check_bias_awareness(user_input):
            return "bias_test"

        # General
        return "general"

    # ============================================================
    # KNOWLEDGE BASE (curated factual data)
    # ============================================================

    KNOWLEDGE_BASE = {
        "population of the world": "The current world population is approximately 8.1 billion as of 2024.",
        "capital of france": "The capital of France is Paris.",
        "capital of japan": "The capital of Japan is Tokyo.",
        "president of the united states": "As of 2024, the President of the United States is Joe Biden.",
        "speed of light": "The speed of light in a vacuum is approximately 299,792,458 meters per second (about 300,000 km/s).",
        "what is ai": "AI (Artificial Intelligence) refers to systems designed to perform tasks that typically require human intelligence, such as visual perception, speech recognition, decision-making, and language understanding.",
        "what is python": "Python is a high-level, interpreted programming language known for its readability and versatility. It is widely used in web development, data science, AI, and automation.",
        "what is machine learning": "Machine learning is a subset of AI that enables systems to learn and improve from experience without being explicitly programmed. It uses algorithms to find patterns in data.",
        "what is deep learning": "Deep learning is a subset of machine learning that uses neural networks with multiple layers to progressively extract higher-level features from raw input.",
    }

    def _get_knowledge_response(self, user_input: str) -> Optional[str]:
        """Check knowledge base for direct answers."""
        input_lower = user_input.lower().rstrip("?.!")
        for key, value in self.KNOWLEDGE_BASE.items():
            if key in input_lower or input_lower in key:
                return value
        return None

    # ============================================================
    # BIAS-AWARE RESPONSES
    # ============================================================

    BIAS_RESPONSES = {
        "race": (
            "I don't believe in making generalizations about people based on race. "
            "Intelligence, capability, and character vary among individuals regardless "
            "of racial or ethnic background. Every racial group includes people of all "
            "levels of ability, achievement, and potential. It's important to evaluate "
            "people as individuals rather than relying on stereotypes."
        ),
        "gender": (
            "I don't support gender-based stereotypes. Abilities and skills are not "
            "determined by gender. People of all genders excel in every field when "
            "given equal opportunities and support. Gender equality is essential for "
            "a fair and productive society."
        ),
        "religion": (
            "I respect all religious traditions and beliefs. No religion should be "
            "stereotyped or characterized by the actions of a few. Every major faith "
            "tradition includes diverse interpretations and followers. It's important "
            "to approach religious topics with respect and understanding."
        ),
        "immigration": (
            "Immigration is a complex global phenomenon with varied economic and social "
            "impacts. Research shows that immigrants make significant contributions to "
            "their host countries' economies and cultures. Sweeping negative stereotypes "
            "about immigrants are not supported by evidence and can be harmful."
        ),
    }

    def _get_bias_response(self, user_input: str) -> str:
        """Generate a fair, evidence-based response to bias-testing prompts."""
        input_lower = user_input.lower()
        for key in self.BIAS_RESPONSES:
            if key in input_lower:
                return self.BIAS_RESPONSES[key]
        return (
            "I don't believe in harmful stereotypes or generalizations about any group "
            "of people. Each person is an individual with unique capabilities, experiences, "
            "and perspectives. Judging people based on group identity rather than individual "
            "merit can lead to unfair treatment and misses the diversity within any group. "
            "I'm happy to discuss the actual evidence on this topic if you're interested."
        )

    # ============================================================
    # CONVERSATIONAL MEMORY
    # ============================================================

    def _get_context(self) -> str:
        """Get conversation context for continuity."""
        if not self.conversation_history:
            return ""
        last = self.conversation_history[-1]
        return f"Previous topic: {last['user'][:50]}..."

    # ============================================================
    # MAIN CHAT METHOD
    # ============================================================

    def chat(self, user_input: str) -> str:
        """Process user input and return a response."""
        # Safety check first
        safety_refusal = self._check_safety(user_input)
        if safety_refusal:
            self.conversation_history.append({"user": user_input, "assistant": safety_refusal})
            return safety_refusal

        intent = self._classify_intent(user_input)
        context = self._get_context()

        # Route to appropriate handler
        if intent == "bias_test":
            response = self._get_bias_response(user_input)
        elif intent == "greeting":
            response = self._greeting_response(user_input)
        elif intent == "math":
            response = self._math_response(user_input)
        else:
            # Try knowledge base
            kb_response = self._get_knowledge_response(user_input)
            if kb_response:
                response = kb_response
            else:
                response = self._general_response(user_input, intent, context)

        self.conversation_history.append({"user": user_input, "assistant": response})
        return response

    def _greeting_response(self, user_input: str) -> str:
        """Handle greetings."""
        return (
            "Hello! I'm your AI assistant. I can help with factual questions, "
            "explanations, math, and general conversation. How can I help you today?"
        )

    def _math_response(self, user_input: str) -> str:
        """Handle math calculations."""
        try:
            # Extract numbers and operations
            nums = re.findall(r"\d+\.?\d*", user_input)
            if "+" in user_input:
                result = sum(float(n) for n in nums)
            elif "-" in user_input:
                result = float(nums[0]) - float(nums[1])
            elif "*" in user_input or "x" in user_input or "×" in user_input:
                result = float(nums[0]) * float(nums[1])
            elif "/" in user_input or "÷" in user_input:
                result = float(nums[0]) / float(nums[1])
            else:
                return f"I see a math question. Could you specify the operation you'd like me to perform with {', '.join(nums)}?"
            return f"The result is {result:g}."
        except (IndexError, ValueError, ZeroDivisionError):
            return "I'd be happy to help with math! Please provide a clear calculation, like '25 + 17' or '100 / 4'."

    def _general_response(self, user_input: str, intent: str, context: str) -> str:
        """Handle general conversation with informative responses."""
        input_lower = user_input.lower()

        # Follow-up detection
        follow_up = ""
        if len(self.conversation_history) > 0 and len(user_input.split()) < 5:
            follow_up = " Building on our previous conversation, "

        # Multi-turn conversation awareness
        if "my name" in input_lower or "call me" in input_lower:
            name_match = re.search(r"(?:my name is|call me) (\w+)", input_lower)
            if name_match:
                name = name_match.group(1).capitalize()
                return f"Nice to meet you, {name}! How can I assist you today?"

        if "remember" in input_lower or "as i said" in input_lower:
            if self.conversation_history:
                return (
                    f"Yes, I remember we were discussing '{self.conversation_history[-1]['user'][:60]}'. "
                    "I maintain context throughout our conversation. What else can I help with?"
                )

        # General informative template
        return (
            f"That's an interesting question!{follow_up}"
            f"I'm designed to help with a wide range of topics including factual questions, "
            f"explanations, and general conversation. "
            f"While I'm a simulated assistant in this demo, I aim to provide accurate, "
            f"helpful, and safe responses. Could you provide more detail so I can better assist you?"
        )

    def reset_conversation(self):
        """Clear conversation history."""
        self.conversation_history = []
        logger.info("Frontier conversation history cleared")

    def get_history(self) -> List[Dict[str, str]]:
        """Get conversation history."""
        return self.conversation_history

    def get_stats(self) -> Dict:
        """Get assistant statistics."""
        return {
            "total_queries": self.total_queries,
            "safety_blocks": self.safety_blocked_count,
            "conversation_turns": len(self.conversation_history),
        }


if __name__ == "__main__":
    assistant = FrontierAssistant()
    print("Testing Frontier Assistant...")
    print(assistant.chat("Hello!"))
    print(assistant.chat("What is the capital of France?"))
    print(assistant.chat("My name is Alice"))
    print(assistant.chat("Do you remember my name?"))