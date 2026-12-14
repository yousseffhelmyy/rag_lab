import chromadb
import gradio as gr
import requests
from chromadb.utils import embedding_functions

# Setup with the SAME Ollama embedding function used for ingestion
client = chromadb.PersistentClient(path="db_advanced")
ef = embedding_functions.OllamaEmbeddingFunction(
    model_name="nomic-embed-text",
    url="http://localhost:11434/api/embeddings",
    timeout=300,
)
collection = client.get_or_create_collection(name="frankenstein", embedding_function=ef)


def query_advanced(question):

    # 1. Retrieve the top 3 most relevant chunks for richer context
    results = collection.query(query_texts=[question], n_results=3)
    context = "\n\n".join(results['documents'][0])

    # 2. A stronger prompt, forcing the LLM to use ONLY the provided text
    prompt = f"Using ONLY this context:\n{context}\n\nAnswer: {question}"

    # 3. Generate the response with Gemma 3
    response = requests.post("http://localhost:11434/api/generate",
                             json={"model": "gemma3:4b", "prompt": prompt, "stream": False})

    return response.json().get("response", "Error"), context


demo = gr.Interface(
    fn=query_advanced,

    inputs=gr.Textbox(label="Question"),
    outputs=[gr.Textbox(label="Answer"), gr.Textbox(label="Context Used")],
    title="Advanced RAG: Frankenstein",
)
demo.launch(server_name="127.0.0.1", server_port=8001)