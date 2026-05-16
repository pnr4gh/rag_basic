from rank_bm25 import BM25Okapi
import pickle
import os


BM25_FILE = "storage/bm25.pkl"

bm25 = None


def build_bm25(documents):

    global bm25

    tokenized_chunks = []

    for doc in documents:

        tokenized_chunks.append(
            doc["chunk"].split()
        )

    bm25 = BM25Okapi(
        tokenized_chunks
    )

    with open(BM25_FILE, "wb") as f:

        pickle.dump(bm25, f)


if os.path.exists(BM25_FILE):

    with open(BM25_FILE, "rb") as f:

        bm25 = pickle.load(f)