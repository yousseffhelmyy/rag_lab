import chromadb
import gradio as gr
import requests
from chromadb.utils import embedding_functions

# Setup: open the same database and embedding model used for ingestion
client = chromadb.PersistentClient(path="db_simple")
ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
collection = client.get_or_create_collection(name="policy", embedding_function=ef)


def query_simple(question):
    # 1. RETRIEVE: Find the single most similar document chunk
    results = collection.query(query_texts=[question], n_results=1)
    context = results['documents'][0][0]


    # 2. AUGMENT: Construct a prompt with the retrieved context
    prompt = f"Context: {context}\n\nQuestion: {question}\nAnswer:"

    # 3. GENERATE: Send the augmented prompt to Ollama
    response = requests.post("http://localhost:11434/api/generate",
                             json={"model": "gemma3:4b", "prompt": prompt, "stream": False})

    return response.json().get("response", "Error"), context


# Gradio screen: one question box, two output boxes
demo = gr.Interface(
    fn=query_simple,
    inputs=gr.Textbox(label="Question"),
    outputs=[gr.Textbox(label="Answer"), gr.Textbox(label="Context Used")],
    title="Simple RAG",

)
demo.launch(server_name="127.0.0.1", server_port=8000)