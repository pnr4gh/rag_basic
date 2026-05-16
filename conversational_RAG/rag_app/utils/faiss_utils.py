import faiss
import numpy as np
import pickle
import os


INDEX_FILE = "storage/faiss.index"

DOC_FILE = "storage/documents.pkl"

dimension = 384


if os.path.exists(INDEX_FILE):

    index = faiss.read_index(INDEX_FILE)

    with open(DOC_FILE, "rb") as f:

        documents = pickle.load(f)

else:

    index = faiss.IndexFlatL2(dimension)

    documents = []


def save_index():

    faiss.write_index(
        index,
        INDEX_FILE
    )

    with open(DOC_FILE, "wb") as f:

        pickle.dump(documents, f)


def add_document(doc_object):

    vector = np.array([doc_object["embedding"]]).astype("float32")

    index.add(vector)

    documents.append(doc_object)

    save_index()