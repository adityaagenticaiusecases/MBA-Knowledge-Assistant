
import os
import json
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

MODEL = "gemini-embedding-001"
DIMENSIONS = 1536
BATCH_SIZE = 3

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = BASE_DIR / "data" / "processed" / "mba_chunks.jsonl"
OUTPUT_FILE = BASE_DIR / "data" / "processed" / "mba_embeddings.jsonl"

if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file")

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Chunks file not found: {INPUT_FILE}")

client = genai.Client(api_key=API_KEY)


# --------------------------------------------------
# LOAD EXISTING EMBEDDINGS
# --------------------------------------------------

def load_existing_embeddings():

    existing_ids = set()

    if OUTPUT_FILE.exists():
        with open(OUTPUT_FILE, "r", encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue

                record = json.loads(line)

                if record.get("chunk_id"):
                    existing_ids.add(record["chunk_id"])

    return existing_ids


# --------------------------------------------------
# LOAD DOCUMENT CHUNKS
# --------------------------------------------------

def load_chunks():

    chunks = []

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                chunks.append(json.loads(line))

    return chunks


# --------------------------------------------------
# GENERATE EMBEDDINGS IN BATCHES
# --------------------------------------------------

def generate_embeddings():

    chunks = load_chunks()
    existing_ids = load_existing_embeddings()

    remaining_chunks = [
        chunk for chunk in chunks
        if chunk["chunk_id"] not in existing_ids
    ]

    print("\nMBA EMBEDDING ENGINE")
    print("--------------------")
    print("Total chunks:", len(chunks))
    print("Already embedded:", len(existing_ids))
    print("Remaining chunks:", len(remaining_chunks))
    print("Batch size:", BATCH_SIZE)

    if not remaining_chunks:
        print("\nAll chunks already have embeddings.")
        return

    successful = 0

    for start in range(0, len(remaining_chunks), BATCH_SIZE):

        batch = remaining_chunks[start:start + BATCH_SIZE]
        texts = [chunk["text"] for chunk in batch]

        print(
            f"\nProcessing batch "
            f"{start // BATCH_SIZE + 1} "
            f"({len(batch)} chunks)"
        )

        try:
            response = client.models.embed_content(
                model=MODEL,
                contents=texts,
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_DOCUMENT",
                    output_dimensionality=DIMENSIONS
                )
            )

            if not response.embeddings:
                raise ValueError("Gemini returned no embeddings.")

            if len(response.embeddings) != len(batch):
                raise ValueError(
                    "Number of returned embeddings does not match batch size."
                )

            records = []

            for chunk, embedding in zip(batch, response.embeddings):

                vector = embedding.values

                if len(vector) != DIMENSIONS:
                    raise ValueError(
                        f"Unexpected embedding dimension: {len(vector)}"
                    )

                record = {
                    **chunk,
                    "embedding_model": MODEL,
                    "embedding_dimensions": DIMENSIONS,
                    "embedding": vector
                }

                records.append(record)

            # Save each successful batch immediately.
            with open(OUTPUT_FILE, "a", encoding="utf-8") as file:
                for record in records:
                    file.write(json.dumps(record, ensure_ascii=False) + "\n")

            successful += len(records)

            print("Batch saved successfully.")
            print("New embeddings generated:", successful)

            # Small pause between requests.
            time.sleep(10)

        except Exception as error:

            error_message = str(error)

            print("\nEMBEDDING ERROR:")
            print(error_message)

            if "429" in error_message or "RESOURCE_EXHAUSTED" in error_message:
                print("\nGemini quota/rate limit reached.")
                print("Progress has been saved.")
                print("Run this script again after quota resets.")
                break

            print("\nProcessing stopped to protect existing progress.")
            raise

    final_ids = load_existing_embeddings()

    print("\n--------------------")
    print("EMBEDDING SUMMARY")
    print("--------------------")
    print("Total chunks:", len(chunks))
    print("Saved embeddings:", len(final_ids))
    print("Remaining:", max(0, len(chunks) - len(final_ids)))


# --------------------------------------------------
# RUN
# --------------------------------------------------

if __name__ == "__main__":
    generate_embeddings()
