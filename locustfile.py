import random
from locust import HttpUser, task, between

SIMPLE_PROMPTS = [
    "what is 2+2?",
    "What is the capital of France?",
    "Hello, how are you?",
    "What color is the sky?",
    "How many days in a week?",
    "What is Python?",
    "Define machine learning in one sentence.",
]

COMPLEX_PROMPTS = [
    "Explain how transformer attention mechanisms work and compare them to RNNs",
    "Analyze the trade-offs between microservices and monolithic architectures step by step",
    "Why does gradient vanishing happen in deep neural networks and how do you fix it?",
    "Compare and contrast supervised vs unsupervised learning with real examples",
    "Explain how KV cache improves inference latency in large language models",
]


class RouterUser(HttpUser):
    wait_time = between(0.5, 2)

    @task
    def route_prompt(self):
        # 60% simple, 40% complex to mirror realistic mixed traffic
        if random.random() < 0.6:
            prompt = random.choice(SIMPLE_PROMPTS)
            name = "/route [simple]"
        else:
            prompt = random.choice(COMPLEX_PROMPTS)
            name = "/route [complex]"

        with self.client.post(
            "/route",
            json={"prompt": prompt},
            name=name,
            catch_response=True,
        ) as resp:
            if resp.status_code != 200:
                resp.failure(f"status {resp.status_code}")
                return
            try:
                body = resp.json()
                if "response" not in body or "metadata" not in body:
                    resp.failure("missing response/metadata keys")
            except ValueError:
                resp.failure("non-JSON response")
