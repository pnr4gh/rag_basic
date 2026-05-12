from django.shortcuts import render
from django.conf import settings
from .models import DocumentChunk
from .utils import chunk_text, get_embedding, find_similar_chunks
from openai import OpenAI
from .faiss_utils import add_to_index
from .faiss_utils import search_index

# Upload page
def upload_view(request):
    error = None

    if request.method == "POST":
        text = request.POST.get("text")
        try:
            chunks = chunk_text(text)

            '''
            for chunk in chunks:
                emb = get_embedding(chunk)
                obj = DocumentChunk(text=chunk)
                obj.set_embedding(emb)
                obj.save()

                '''
            # Add to FAISS index
            for chunk in chunks:
                emb = get_embedding(chunk)
                add_to_index(emb, chunk)   


            return render(request, "upload.html", {"message": "Document processed successfully!"})
        except Exception as exc:
            error = str(exc)

    return render(request, "upload.html", {"error": error})


# Ask question page
def ask_view(request):
    answer = None
    error = None

    if request.method == "POST":
        try:
            if not settings.OPENAI_API_KEY:
                raise ValueError("OPENAI_API_KEY is missing. Add it to your .env file.")

            client = OpenAI(api_key=settings.OPENAI_API_KEY)

            query = request.POST.get("question")

            query_emb = get_embedding(query)
            #contexts = find_similar_chunks(query_emb)
            contexts = search_index(query_emb)
            context_text = "\n".join(contexts)

            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "Answer only from context"},
                    {"role": "user", "content": f"Context:\n{context_text}\n\nQuestion: {query}"}
                ]
            )

            answer = response.choices[0].message.content
        except Exception as exc:
            error = str(exc)

    return render(request, "ask.html", {"answer": answer, "error": error})
# Create your views here.
