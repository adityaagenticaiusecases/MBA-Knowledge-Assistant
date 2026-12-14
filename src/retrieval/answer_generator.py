
import os
from dotenv import load_dotenv
from google import genai

from retriever import retrieve_documents

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY missing in .env")

client = genai.Client(api_key=API_KEY)

MODEL = "gemini-2.5-flash"


def build_context(matches):

    context = ""

    for i, item in enumerate(matches, start=1):

        context += f"""
SOURCE {i}
Document: {item['source_file']}
Location: {item['location']}
Content:
{item['text']}

-------------------------
"""

    return context


def generate_answer(question):

    print("\nSearching your MBA documents...")

    matches = retrieve_documents(question, top_k=5)

    if not matches:
        return (
            "I could not find relevant information in your "
            "MBA documents. Please try another question."
        )

    context = build_context(matches)

    prompt = f"""
You are a personal MBA knowledge assistant.

Your primary responsibility is to answer questions using
the user's uploaded MBA materials.

STRICT INSTRUCTIONS:

1. Use the retrieved documents as your primary evidence.
2. Do not invent facts, case details, numbers or quotations.
3. If the documents do not contain enough information,
   clearly say so.
4. Separate information found in the documents from
   your own explanations.
5. Explain MBA concepts clearly with practical examples.
6. Cite the source filename and page, slide or sheet
   wherever the retrieved metadata provides it.
7. If sources disagree, explain the disagreement.
8. You may use general MBA knowledge to clarify concepts,
   but label it as additional explanation.

RESPONSE FORMAT:

Answer:
Give a clear and structured answer.

Evidence from my MBA materials:
Explain what the retrieved documents say.

Sources:
List the relevant filenames and page/slide/sheet locations.

Limitations:
Mention anything the retrieved material does not establish.

USER QUESTION:
{question}

RETRIEVED MBA DOCUMENTS:
{context}
"""

    print("Generating answer with Gemini...")

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt
    )

    return response.text


if __name__ == "__main__":

    question = input(
        "\nAsk your MBA knowledge assistant: "
    ).strip()

    if question:

        try:
            answer = generate_answer(question)

            print("\n" + "=" * 70)
            print("MBA KNOWLEDGE ASSISTANT")
            print("=" * 70)

            print("\n" + answer)

        except Exception as error:
            print("\nError:", error)
