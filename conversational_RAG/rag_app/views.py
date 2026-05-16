from multiprocessing import context
import os
from pathlib import Path

from django.shortcuts import render

from openai import OpenAI

from .utils.document_ingestion import ingest_document

from .utils.retrieval_pipeline import (
    filter_documents,
    hybrid_search
)

from .utils.reranker_utils import rerank


BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / ".env"

if ENV_PATH.exists():
    with open(ENV_PATH, "r", encoding="utf-8") as env_file:
        for line in env_file:
            line = line.strip()

            if not line or line.startswith("#") or "=" not in line:
                continue

            key, value = line.split("=", 1)
            os.environ[key.strip()] = value.strip().strip('"').strip("'")

client = None
client_api_key = None


def get_openai_client():
    global client, client_api_key

    openai_api_key = os.getenv("OPENAI_API_KEY")

    if client is not None and client_api_key == openai_api_key:
        return client

    if not openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is missing. Set it in .env file.")

    client = OpenAI(api_key=openai_api_key)
    client_api_key = openai_api_key
    return client

UPLOAD_DIR = "uploaded_docs"


def home(request):

    if request.method == "POST":

        pdf = request.FILES["pdf"]

        department = request.POST["department"]

        document_type = request.POST["document_type"]

        os.makedirs(
            UPLOAD_DIR,
            exist_ok=True
        )

        save_path = os.path.join(
            UPLOAD_DIR,
            pdf.name
        )

        with open(save_path, "wb+") as f:

            for chunk in pdf.chunks():

                f.write(chunk)

        ingest_document(

            pdf_path=save_path,

            source=pdf.name,

            department=department,

            document_type=document_type
        )

        return render(
            request,
            "rag_app/home.html",
            {
                "message": "PDF Uploaded Successfully"
            }
        )

    return render(
        request,
        "rag_app/home.html"
    )


def rewrite_query(
    chat_history,
    current_query
):

    client = get_openai_client()

    prompt = f"""
You are a query rewriting assistant.

Conversation History:
{chat_history}

Current User Question:
{current_query}

Rewrite the question into
a standalone search query.

Only return rewritten query.
"""

    response = client.chat.completions.create(

        model="gpt-4o-mini",

        messages=[

            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    rewritten_query = (
        response
        .choices[0]
        .message
        .content
    )

    return rewritten_query


def generate_answer(
    context,
    query
):

    client = get_openai_client()

    system_prompt = """

You are an enterprise document assistant.

Carefully analyze ALL provided context.

Some answers may require combining information
from multiple context sections.

If evidence exists across multiple chunks,
infer carefully.

If answer truly unavailable,
say you don't know.

"""

    response = client.chat.completions.create(

        model="gpt-4o-mini",

        messages=[

            {
                "role": "system",
                "content": system_prompt
            },

            {
                "role": "user",
                "content": f"""

Context:
{context}

Question:
{query}
"""
            }
        ]
    )

    answer = (
        response
        .choices[0]
        .message
        .content
    )

    return answer


def chat_view(request):

    if "chat_history" not in request.session:

        request.session["chat_history"] = []

    chat_history = request.session["chat_history"]

    if request.method == "POST":

        query = request.POST["query"]

        department = request.POST.get(
            "department"
        )

        standalone_query = rewrite_query(

            chat_history=chat_history,

            current_query=query
        )

        filtered_docs = filter_documents(

            department=department
        )

        retrieved_docs = hybrid_search(

            query=standalone_query,

            filtered_docs=filtered_docs,

            top_k=10
        )
        '''
        print("\n========== RETRIEVED DOCS ==========\n")

        for score, doc in retrieved_docs:

            print("\nSCORE:", score)

            print("\nSOURCE:", doc["source"])

            print("\nCHUNK:\n")

            print(doc["chunk"][:1000])

            print("\n" + "=" * 80)'''

        reranked_docs = rerank(

            query=standalone_query,

            retrieved_docs=retrieved_docs
        )

       
        top_score = reranked_docs[0][0]
        
        if False:

            answer = (
                "No reliable information found."
            )

        else:

            context = ""

            sources = []

            for score, doc in reranked_docs[:8]:

                context += f"""

Source:
{doc['source']}

Department:
{doc['department']}

Document Type:
{doc['document_type']}

Content:
{doc['chunk']}

"""

                sources.append(
                    doc["source"]
                )

            print("\n========== FINAL CONTEXT ==========\n")

            print(context)

            print("\n===================================\n")

            answer = generate_answer(

                context=context,

                query=query
            )

            unique_sources = list(
                set(sources)
            )

            answer += "\n\nSources:\n"

            for source in unique_sources:

                answer += f"- {source}\n"

        chat_history.append({

            "role": "user",

            "content": query
        })

        chat_history.append({

            "role": "assistant",

            "content": answer
        })

        MAX_HISTORY = 10

        chat_history = chat_history[-MAX_HISTORY:]

        request.session["chat_history"] = (
            chat_history
        )

    return render(

        request,

        "rag_app/chat.html",

        {
            "messages": chat_history
        }
    )