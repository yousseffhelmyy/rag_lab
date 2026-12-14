import uuid

import chromadb
import requests
from chromadb.utils import embedding_functions

client = chromadb.PersistentClient(path="db_advanced")

# 1. Use Ollama for embeddings, not a local model
ef = embedding_functions.OllamaEmbeddingFunction(
    model_name="nomic-embed-text",
    url="http://localhost:11434/api/embeddings",
    timeout=300,
)
collection = client.get_or_create_collection(name="frankenstein", embedding_function=ef)


# 2. Download the full text and split by paragraph for better context
text = requests.get("https://www.gutenberg.org/cache/epub/84/pg84.txt").text
text = text.replace("\r\n", "\n")  # make blank lines splittable
chunks = [c for c in text.split('\n\n') if len(c) > 50]
print(f"Found {len(chunks)} paragraphs")

# 3. Add to the database in batches of 50 to manage memory
for i in range(0, len(chunks), 50):
    batch = chunks[i : i + 50]
    ids = [str(uuid.uuid4()) for _ in batch]
    collection.add(documents=batch, ids=ids)
    print(f"Ingested batch {i}")

print("Advanced ingestion complete!")