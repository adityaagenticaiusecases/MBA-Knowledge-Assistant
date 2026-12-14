
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pinecone import Pinecone

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

INDEX_NAME = os.getenv(
    "PINECONE_INDEX_NAME",
    "mba-knowledge-index"
)

NAMESPACE = "mba-documents"
EMBEDDING_MODEL = "gemini-embedding-001"
DIMENSION = 1536
TOP_K = 5

# --------------------------------------------------
# VALIDATE KEYS
# --------------------------------------------------

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY missing in .env")

if not PINECONE_API_KEY:
    raise ValueError("PINECONE_API_KEY missing in .env")

# --------------------------------------------------
# CONNECT TO GEMINI AND PINECONE
# --------------------------------------------------

gemini_client = genai.Client(
    api_key=GEMINI_API_KEY
)

pc = Pinecone(
    api_key=PINECONE_API_KEY
)

index = pc.Index(INDEX_NAME)

# --------------------------------------------------
# GENERATE QUESTION EMBEDDING
# --------------------------------------------------

def create_query_embedding(question):

    response = gemini_client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=question,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=DIMENSION
        )
    )

    vector = response.embeddings[0].values

    if len(vector) != DIMENSION:
        raise ValueError(
            f"Expected {DIMENSION} dimensions, got {len(vector)}"
        )

    return vector


# --------------------------------------------------
# SEARCH PINECONE
# --------------------------------------------------

def retrieve_documents(question, top_k=TOP_K):

    print("\nCreating question embedding...")

    query_vector = create_query_embedding(question)

    print("Searching MBA knowledge database...")

    results = index.query(
        namespace=NAMESPACE,
        vector=query_vector,
        top_k=top_k,
        include_metadata=True
    )

    matches = []

    for match in results.matches:

        metadata = match.metadata or {}

        matches.append({
            "score": match.score,
            "source_file": metadata.get(
                "source_file", "Unknown source"
            ),
            "file_type": metadata.get(
                "file_type", "Unknown"
            ),
            "location": metadata.get(
                "location", "Location unavailable"
            ),
            "text": metadata.get(
                "text", "Text unavailable"
            )
        })

    return matches


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

def display_results(question, matches):

    print("\n" + "=" * 65)
    print("MBA KNOWLEDGE RETRIEVAL RESULTS")
    print("=" * 65)

    print("\nQUESTION:", question)

    if not matches:
        print("\nNo matching documents found.")
        return

    for number, result in enumerate(matches, start=1):

        print("\n" + "-" * 65)
        print(f"RESULT {number}")
        print("-" * 65)

        print("Relevance score:", round(result["score"], 4))
        print("Source:", result["source_file"])
        print("File type:", result["file_type"])
        print("Page / Slide / Sheet:", result["location"])

        print("\nRETRIEVED CONTENT:")
        print(result["text"])


# --------------------------------------------------
# MAIN PROGRAM
# --------------------------------------------------

if __name__ == "__main__":

    question = input(
        "\nAsk a question about your MBA materials: "
    ).strip()

    if not question:
        print("Please enter a question.")
    else:
        try:
            matches = retrieve_documents(question)
            display_results(question, matches)

        except Exception as error:
            print("\nRetrieval failed:")
            print(error)
