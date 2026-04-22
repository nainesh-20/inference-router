import httpx

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "gemma3:1b"

# Routing configurations. cost_per_1M_tokens simulates tiered pricing —
# fast_mode mirrors small-model rates, thorough_mode mirrors large-model rates.
COST_CONFIG = {
    "fast_mode": {
        "max_tokens": 150,
        "temperature": 0.3,
        "cost_per_1M_tokens": 0.06,
    },
    "thorough_mode": {
        "max_tokens": 800,
        "temperature": 0.7,
        "cost_per_1M_tokens": 0.18,
    },
}


async def call_ollama(prompt: str, mode: str) -> dict:
    config = COST_CONFIG[mode]

    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,  # required for eval_count to be populated in the response
        "options": {
            "temperature": config["temperature"],
            "num_predict": config["max_tokens"],  # Ollama uses num_predict, not max_tokens
        },
    }

    async with httpx.AsyncClient(timeout=120.0) as client:
        response = await client.post(OLLAMA_URL, json=payload)
        response.raise_for_status()
        data = response.json()

    text = data["response"]
    output_tokens = data.get("eval_count", 0)
    input_tokens = data.get("prompt_eval_count", 0)  # absent when prompt is cached by Ollama

    cost = (input_tokens + output_tokens) / 1_000_000 * config["cost_per_1M_tokens"]

    return {
        "text": text,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "estimated_cost_usd": cost,
    }
