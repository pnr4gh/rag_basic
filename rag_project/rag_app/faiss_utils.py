import faiss
import numpy as np

dimension = 1536  # OpenAI embedding size

index = faiss.IndexFlatL2(dimension)

documents = []  # store text separately

def add_to_index(embedding, text):
    vector = np.array([embedding]).astype("float32")
    index.add(vector)
    documents.append(text)

def search_index(query_embedding, top_k=3):
    vector = np.array([query_embedding]).astype("float32")
    distances, indices = index.search(vector, top_k)

    results = [documents[i] for i in indices[0]]
    return results