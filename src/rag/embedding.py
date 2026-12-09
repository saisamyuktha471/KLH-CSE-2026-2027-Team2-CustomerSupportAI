
import requests


class FAQEmbedding:

    def __init__(self):
        self.model = "nomic-embed-text:latest"
        self.api_url = "http://localhost:11434/api/embeddings"

        print("Ollama embedding model is ready!")

    def generate_embeddings(self, texts):
        """Generate embeddings for FAQ texts."""

        if not texts:
            return []

        embeddings = []

        for text in texts:

            if not isinstance(text, str) or not text.strip():
                raise ValueError("FAQ text cannot be empty.")

            try:
                response = requests.post(
                    self.api_url,
                    json={
                        "model": self.model,
                        "prompt": text
                    },
                    timeout=120
                )

                response.raise_for_status()

                result = response.json()
                embedding = result.get("embedding")

                if not embedding:
                    raise ValueError(
                        "Ollama returned an empty embedding."
                    )

                embeddings.append(embedding)

            except requests.exceptions.RequestException as error:
                raise RuntimeError(
                    f"Embedding generation failed: {error}"
                )

        return embeddings


if __name__ == "__main__":

    embedding_model = FAQEmbedding()

    sample_texts = [
        "How can I reset my password?",
        "How can I track my order?",
        "What is the refund policy?"
    ]

    try:
        vectors = embedding_model.generate_embeddings(sample_texts)

        print("\nEmbedding Results:")
        print("Number of texts:", len(sample_texts))
        print("Embedding dimensions:", len(vectors[0]))
        print("All embeddings generated successfully!")

    except Exception as error:
        print("Error:", error)
