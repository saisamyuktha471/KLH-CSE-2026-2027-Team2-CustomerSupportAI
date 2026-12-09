
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.rag.vector_store import FAQVectorStore


class FAQRetriever:

    def __init__(self, max_distance=0.40):
        self.vector_store = FAQVectorStore()
        self.max_distance = max_distance

    def retrieve(self, question, top_k=3):

        if not question or not question.strip():
            return []

        if top_k <= 0:
            return []

        # Search ChromaDB
        results = self.vector_store.search_faqs(
            question,
            top_k=top_k
        )

        retrieved_faqs = []

        documents = results.get("documents") or [[]]
        metadatas = results.get("metadatas") or [[]]
        distances = results.get("distances") or [[]]

        if not documents[0] or not metadatas[0] or not distances[0]:
            return []

        # Check the relevance of each FAQ
        for document, metadata, distance in zip(
            documents[0],
            metadatas[0],
            distances[0]
        ):

            # Reject results that are too far from the question
            if distance is None or distance > self.max_distance:
                continue

            retrieved_faqs.append({
                "document": document,
                "category": metadata.get("category", ""),
                "question": metadata.get("question", ""),
                "answer": metadata.get("answer", ""),
                "distance": float(distance)
            })

        return retrieved_faqs


if __name__ == "__main__":

    retriever = FAQRetriever(max_distance=0.40)

    question = "My order has not arrived. What should I do?"

    print("\nCustomer Question:", question)
    print("\nRetrieved FAQs:")

    faqs = retriever.retrieve(question)

    if faqs:
        for index, faq in enumerate(faqs, start=1):
            print(f"\nFAQ {index}")
            print("Question:", faq["question"])
            print("Answer:", faq["answer"])
            print("Category:", faq["category"])
            print("Distance:", round(faq["distance"], 4))
    else:
        print("No relevant FAQ found.")
        print("The chatbot should respond with I don't know.")
