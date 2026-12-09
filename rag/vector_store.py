
import csv
from pathlib import Path
import chromadb
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from rag.embedding import FAQEmbedding
from rag.embedding import FAQEmbedding


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FAQ_FILE = PROJECT_ROOT / "data" / "faqs.csv"
DB_FOLDER = PROJECT_ROOT / "rag" / "chroma_db"


class FAQVectorStore:
    def __init__(self):
        self.embedding_model = FAQEmbedding()

        self.client = chromadb.PersistentClient(
            path=str(DB_FOLDER)
        )

        self.collection = self.client.get_or_create_collection(
            name="customer_support_faqs",
            metadata={"hnsw:space": "cosine"}
        )

    def load_faqs(self):
        with open(FAQ_FILE, "r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(
                line for line in file if line.strip()
            )
            faqs = list(reader)

        if not faqs:
            raise ValueError("No FAQs found in faqs.csv")

        return faqs

    def add_faqs(self):
        faqs = self.load_faqs()

        ids = []
        documents = []
        metadatas = []

        for faq in faqs:
            faq_id = str(faq["faq_id"])

            ids.append(faq_id)
            documents.append(
                f"Question: {faq['question']}\nAnswer: {faq['answer']}"
            )
            metadatas.append({
                "category": faq["category"],
                "question": faq["question"],
                "answer": faq["answer"]
            })

        embeddings = self.embedding_model.generate_embeddings(
            documents
        )

        self.collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings
        )

        print("\nFAQs stored successfully!")
        print("Total FAQs:", len(faqs))
        print("Stored records:", self.collection.count())

    def search_faqs(self, question, top_k=3):
        query_embedding = (
            self.embedding_model.generate_embeddings([question])[0]
        )

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )

        return results


if __name__ == "__main__":
    store = FAQVectorStore()
    store.add_faqs()

    print("\nTesting FAQ retrieval...")

    results = store.search_faqs(
        "How can I reset my password?"
    )

    for document, metadata in zip(
        results["documents"][0],
        results["metadatas"][0]
    ):
        print("\nRetrieved FAQ:")
        print(document)
        print("Category:", metadata["category"])
