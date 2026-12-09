
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.rag.retriever import FAQRetriever
from src.llm.llm_client import LLMClient


class RAGChatbot:

    def __init__(self):
        self.retriever = FAQRetriever()
        self.llm = LLMClient()

        # Fallback responses in supported languages
        self.fallback_messages = {
            "English": (
                "I don't know the answer based on the available FAQs. "
                "Please contact customer support for further assistance."
            ),
            "Telugu": (
                "అందుబాటులో ఉన్న FAQ సమాచారంలో ఈ ప్రశ్నకు సమాధానం లేదు. "
                "దయచేసి మరింత సహాయం కోసం కస్టమర్ సపోర్ట్‌ను సంప్రదించండి."
            ),
            "Hindi": (
                "उपलब्ध FAQ जानकारी में इस प्रश्न का उत्तर नहीं है। "
                "कृपया अधिक सहायता के लिए ग्राहक सहायता से संपर्क करें।"
            )
        }

    def get_answer(
        self,
        question,
        language="English",
        temperature=0.2,
        top_p=0.9
    ):

        # Retrieve relevant FAQs
        retrieved_faqs = self.retriever.retrieve(
            question,
            top_k=3
        )

        # If no relevant FAQ is found, do not call the LLM
        if not retrieved_faqs:

            fallback = self.fallback_messages.get(
                language,
                self.fallback_messages["English"]
            )

            result = {
                "response": fallback,
                "language": language,
                "input_tokens": 0,
                "output_tokens": 0,
                "response_time": 0.0,
                "cost": 0.0,
                "temperature": temperature,
                "top_p": top_p
            }

            return result, []

        # Prepare FAQ context
        context = "\n\n".join(
            [
                f"Question: {faq['question']}\n"
                f"Answer: {faq['answer']}"
                for faq in retrieved_faqs
            ]
        )

        # Existing prompting preserved exactly
        prompt = f"""
You are a helpful customer support assistant.

Answer the customer's question using only the FAQ information below.

Rules:
1. Give clear and polite answers.
2. Do not invent order details or company policies.
3. If the FAQs do not contain enough information, say so.
4. Recommend contacting customer support when necessary.
5. Never reveal another customer's private information.

FAQ Information:
{context}

Customer Question:
{question}

Answer:
"""

        # Generate multilingual response
        result = self.llm.generate_response(
            prompt,
            language=language,
            temperature=temperature,
            top_p=top_p
        )

        return result, retrieved_faqs


if __name__ == "__main__":

    chatbot = RAGChatbot()

    print("\n===== RAG CUSTOMER SUPPORT CHATBOT =====")

    print("\nSupported languages:")
    print("1. English")
    print("2. Telugu")
    print("3. Hindi")

    while True:

        question = input("\nCustomer: ")

        if question.lower().strip() in ["exit", "quit"]:
            print("Chatbot closed.")
            break

        if not question.strip():
            print("Please enter a question.")
            continue

        language = input(
            "Choose language (English/Telugu/Hindi): "
        ).strip().capitalize()

        if language not in ["English", "Telugu", "Hindi"]:
            print("Invalid language. English selected.")
            language = "English"

        result, faqs = chatbot.get_answer(
            question,
            language=language,
            temperature=0.2,
            top_p=0.9
        )

        print("\nChatbot:", result["response"])

        print("\nRetrieved FAQ Sources:")

        if faqs:
            for faq in faqs:
                print("-", faq["question"])
        else:
            print("No relevant FAQ found.")

        print("\nPerformance Details:")
        print("Language:", language)
        print("Input Tokens:", result["input_tokens"])
        print("Output Tokens:", result["output_tokens"])
        print(
            "Response Time:",
            result["response_time"],
            "seconds"
        )
        print("Cost: $", result["cost"])
        print("Temperature:", result["temperature"])
        print("Top-p:", result["top_p"])
