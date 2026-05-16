import numpy as np

from .faiss_utils import documents

from .embedding_utils import embedding_model

from . import bm25_utils


def filter_documents(
    department=None,
    document_type=None
):

    filtered_docs = []

    for doc in documents:

        if department:

            if doc["department"] != department:
                continue

        if document_type:

            if doc["document_type"] != document_type:
                continue

        filtered_docs.append(doc)

    return filtered_docs


def hybrid_search(
    query,
    filtered_docs,
    top_k=10
):

    query_embedding = embedding_model.encode(
        query
    )

    query_vector = np.array(
        query_embedding
    )

    results = []
    scores = []

    bm25 = bm25_utils.bm25

    if bm25 is None:

        return []

    bm25_scores = bm25.get_scores(
        query.split()
    )

    for idx, doc in enumerate(filtered_docs):

        semantic_score = np.dot(
            query_vector,
            doc["embedding"]
        )

        keyword_score = bm25_scores[idx]

        final_score = (
            0.7*semantic_score
            +
            0.3*keyword_score
        )
        scores.append(final_score)
        results.append(
            (final_score, doc)
        )

    scores.sort(reverse=True)
    
    results.sort(
        reverse=True,
        key=lambda x: x[0]
    )
    '''
    print("Results start")
    print(results[0][0])
    print(scores[0])
    print("Results end") '''

    return results[:top_k]