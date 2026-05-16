from sentence_transformers import CrossEncoder


reranker = CrossEncoder(
    'cross-encoder/ms-marco-MiniLM-L-6-v2'
)


def rerank(query, retrieved_docs):

    pairs = [

        [query, doc["chunk"]]

        for _, doc in retrieved_docs
    ]

    rerank_scores = reranker.predict(pairs)

    reranked_results = []

    for idx, (_, doc) in enumerate(retrieved_docs):

        reranked_results.append(

            (
                rerank_scores[idx],
                doc
            )
        )

    reranked_results.sort(

        reverse=True,

        key=lambda x: x[0]
    )
    
    return reranked_results