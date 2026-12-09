
import requests
import time
import tiktoken


class LLMClient:

    def __init__(self, model="llama3.2:latest"):
        self.model = model
        self.api_url = "http://localhost:11434/api/generate"

        # Cost per 1 million tokens.
        # Ollama runs locally, so default cost is zero.
        self.input_cost_per_million = 0.0
        self.output_cost_per_million = 0.0

        try:
            self.encoding = tiktoken.get_encoding("cl100k_base")
        except Exception:
            self.encoding = None

    def count_tokens(self, text):
        """Estimate token count."""

        try:
            if self.encoding:
                return len(self.encoding.encode(text))

            return len(text.split())

        except Exception:
            return len(text.split())

    def calculate_cost(self, input_tokens, output_tokens):
        """Calculate API cost."""

        input_cost = (
            input_tokens / 1_000_000
        ) * self.input_cost_per_million

        output_cost = (
            output_tokens / 1_000_000
        ) * self.output_cost_per_million

        return round(input_cost + output_cost, 8)

    def generate_response(
        self,
        prompt,
        language="English",
        temperature=0.2,
        top_p=0.9
    ):
        """
        Generate multilingual customer support responses
        using Ollama with temperature and top-p.
        """

        start_time = time.time()

        # Supported languages
        languages = {
            "english": "English",
            "telugu": "Telugu",
            "hindi": "Hindi"
        }

        selected_language = languages.get(language.lower())

        if selected_language is None:
            return {
                "response": "Unsupported language. Choose English, Telugu or Hindi.",
                "input_tokens": 0,
                "output_tokens": 0,
                "response_time": 0,
                "cost": 0.0
            }

        # Validate generation settings
        temperature = max(0.0, min(temperature, 2.0))
        top_p = max(0.0, min(top_p, 1.0))

        # Add language instruction without modifying prompting files
        final_prompt = (
            f"Respond only in {selected_language}. "
            f"Use simple and clear language suitable for customer support.\n\n"
            f"{prompt}"
        )

        payload = {
            "model": self.model,
            "prompt": final_prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "top_p": top_p
            }
        }

        try:
            response = requests.post(
                self.api_url,
                json=payload,
                timeout=180
            )

            response.raise_for_status()
            result = response.json()

            answer = result.get("response", "").strip()

            elapsed_time = round(
                time.time() - start_time, 2
            )

            # Use actual Ollama token counts when available
            input_tokens = result.get("prompt_eval_count")
            output_tokens = result.get("eval_count")

            # Fall back to estimated token counts
            if input_tokens is None:
                input_tokens = self.count_tokens(final_prompt)

            if output_tokens is None:
                output_tokens = self.count_tokens(answer)

            cost = self.calculate_cost(
                input_tokens,
                output_tokens
            )

            return {
                "response": answer,
                "language": selected_language,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "response_time": elapsed_time,
                "cost": cost,
                "temperature": temperature,
                "top_p": top_p
            }

        except requests.exceptions.RequestException as error:

            return {
                "response": f"LLM connection error: {error}",
                "language": selected_language,
                "input_tokens": 0,
                "output_tokens": 0,
                "response_time": round(time.time() - start_time, 2),
                "cost": 0.0,
                "temperature": temperature,
                "top_p": top_p
            }


if __name__ == "__main__":

    client = LLMClient()

    prompt = (
        "A customer asks: How can I reset my password? "
        "Give a short and clear answer."
    )

    # Test English, Telugu and Hindi
    for language in ["English", "Telugu", "Hindi"]:

        print("\n" + "=" * 45)
        print("Language:", language)

        result = client.generate_response(
            prompt=prompt,
            language=language,
            temperature=0.2,
            top_p=0.9
        )

        print("\nCustomer Support Response:")
        print(result["response"])

        print("\nPerformance Details:")
        print("Input Tokens:", result["input_tokens"])
        print("Output Tokens:", result["output_tokens"])
        print("Response Time:", result["response_time"], "seconds")
        print("Cost: $", result["cost"])
        print("Temperature:", result["temperature"])
        print("Top-p:", result["top_p"])
