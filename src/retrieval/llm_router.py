
import os
from dotenv import load_dotenv
from google import genai
from openai import OpenAI

load_dotenv()


def generate_with_gemini(prompt):
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY missing")

    client = genai.Client(api_key=api_key)

    response = client.models.generate_content(
        model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        contents=prompt
    )

    if not response.text:
        raise ValueError("Gemini returned an empty response")

    return response.text


def generate_with_openai(prompt):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY missing")

    client = OpenAI(api_key=api_key)

    response = client.chat.completions.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        messages=[{"role": "user", "content": prompt}]
    )

    answer = response.choices[0].message.content
    if not answer:
        raise ValueError("OpenAI returned an empty response")

    return answer



def generate_with_openrouter(prompt):
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY missing")

    client = OpenAI(
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
        timeout=45.0,
        max_retries=0
    )

    response = client.chat.completions.create(
        model=os.getenv("OPENROUTER_MODEL", "openrouter/free"),
        messages=[{"role": "user", "content": prompt}]
    )

    answer = response.choices[0].message.content
    if not answer:
        raise ValueError("OpenRouter returned an empty response")

    return answer



def generate_with_deepseek(prompt):
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise ValueError("DEEPSEEK_API_KEY missing")

    client = OpenAI(
        api_key=api_key,
        base_url="https://api.deepseek.com"
    )

    response = client.chat.completions.create(
        model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
        messages=[{"role": "user", "content": prompt}]
    )

    answer = response.choices[0].message.content
    if not answer:
        raise ValueError("DeepSeek returned an empty response")

    return answer


PROVIDERS = {
    "gemini": generate_with_gemini,
    "openai": generate_with_openai,
    "openrouter": generate_with_openrouter,
    "deepseek": generate_with_deepseek
}


def generate_answer_with_fallback(prompt):

    provider_order = os.getenv(
        "LLM_PROVIDER_ORDER",
        "gemini,openai,openrouter"
    )

    providers = [
        item.strip().lower()
        for item in provider_order.split(",")
        if item.strip()
    ]

    errors = []

    for provider in providers:

        if provider not in PROVIDERS:
            errors.append(f"{provider}: Unknown provider")
            continue

        if provider == "deepseek" and os.getenv(
            "ENABLE_DEEPSEEK", "false"
        ).lower() != "true":
            continue

        try:
            print(f"\nTrying LLM provider: {provider}")

            answer = PROVIDERS[provider](prompt)

            print(f"SUCCESS: Answer generated using {provider}")

            return answer

        except Exception as error:
            message = str(error).replace("\n", " ")[:250]
            errors.append(
                f"{provider}: {type(error).__name__}: {message}"
            )
            print(f"Provider failed: {provider}")

    raise RuntimeError(
        "All configured LLM providers failed:\n"
        + "\n".join(errors)
    )
