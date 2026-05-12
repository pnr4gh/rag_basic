import numpy as np
from django.conf import settings
from openai import OpenAI


def get_openai_client():
    if not settings.OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY is missing. Add it to your .env file.")
    return OpenAI(api_key=settings.OPENAI_API_KEY)

def chunk_text(text, chunk_size=200):
    words = text.split()
    return [" ".join(words[i:i+chunk_size]) for i in range(0, len(words), chunk_size)]


def get_embedding(text):
    client = get_openai_client()
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return response.data[0].embedding


def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def find_similar_chunks(query_embedding, top_k=3):
    from .models import DocumentChunk

    chunks = DocumentChunk.objects.all()
    scored = []

    for chunk in chunks:
        score = cosine_similarity(query_embedding, chunk.get_embedding())
        scored.append((score, chunk.text))

    scored.sort(reverse=True)
    return [text for _, text in scored[:top_k]]


   