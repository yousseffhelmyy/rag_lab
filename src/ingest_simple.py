import chromadb
from chromadb.utils import embedding_functions

# 1. Connect to on-disk storage
client = chromadb.PersistentClient(path="db_simple")

# 2. Load the local embedding model
ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")

# 3. Create our "policy" collection
collection = client.get_or_create_collection(name="policy", embedding_function=ef)

# 4. Read the text file and split by line
with open("docs/company_policy.txt", "r") as f:
    documents = [line for line in f.read().split('\n') if line.strip()]
    ids = [f"id_{i}" for i in range(len(documents))]


# 5. The magic moment: Text is embedded and stored
collection.add(documents=documents, ids=ids)

print("Simple ingestion complete!")