
from dotenv import load_dotenv

from retriever import retrieve_documents
from llm_router import generate_answer_with_fallback

load_dotenv()


def build_context(matches):

    context = ""

    for i, item in enumerate(matches, start=1):

        source = item.get("source_file", "Unknown")
        location = item.get("location", "Not specified")
        file_type = item.get("file_type", "Unknown")
        text = item.get("text", "")

        context += f"""
SOURCE {i}

Document: {source}
File type: {file_type}
Location: {location}

Content:
{text}

-----------------------------------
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

    print(f"Retrieved {len(matches)} relevant passages.")

    context = build_context(matches)

    prompt = f"""
You are a personal MBA Knowledge Assistant.

Your primary responsibility is to answer questions
using the user's uploaded MBA materials.

STRICT INSTRUCTIONS:

1. Use retrieved MBA documents as your primary evidence.
2. Never invent facts, case details, numbers or quotations.
3. If the documents do not contain enough information,
   clearly mention the limitation.
4. Separate information from the documents and your
   additional explanations.
5. Explain MBA concepts in clear, structured language.
6. Cite source filenames and page, slide or sheet
   locations wherever available.
7. If sources disagree, explain the disagreement.
8. General MBA knowledge can be used for clarification,
   but label it as additional explanation.
9. Do not claim that an example comes from the user's
   documents unless it is actually present there.

RESPONSE FORMAT:

## Answer
Give a clear and structured answer.

## Evidence from my MBA materials
Explain what the retrieved documents say.

## Sources
List filenames and page, slide or sheet locations.

## Additional explanation
Include relevant general knowledge, clearly labelled.

## Limitations
Mention anything the retrieved material does not establish.

USER QUESTION:
{question}

RETRIEVED MBA DOCUMENTS:
{context}
"""

    print("\nGenerating your answer using the LLM fallback system...")

    answer = generate_answer_with_fallback(prompt)

    return answer


if __name__ == "__main__":

    question = input(
        "\nAsk your MBA Knowledge Assistant: "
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
