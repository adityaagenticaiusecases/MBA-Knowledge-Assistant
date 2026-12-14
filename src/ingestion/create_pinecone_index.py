
import os
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

api_key = os.getenv("PINECONE_API_KEY")
index_name = os.getenv("PINECONE_INDEX_NAME", "mba-knowledge-index")

if not api_key:
    raise ValueError("PINECONE_API_KEY missing in .env")

pc = Pinecone(api_key=api_key)

existing = pc.list_indexes().names()

if index_name not in existing:
    print("Creating Pinecone index...")

    pc.create_index(
        name=index_name,
        dimension=1536,
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        )
    )
else:
    print("Index already exists.")

while not pc.describe_index(index_name).status["ready"]:
    import time
    print("Waiting for index...")
    time.sleep(5)

print("\nPinecone index is ready!")
print("Index:", index_name)
print("Dimension: 1536")
print("Metric: cosine")
print("Namespace for documents: mba-documents")
