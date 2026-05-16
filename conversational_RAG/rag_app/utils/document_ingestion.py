from datetime import datetime

from .pdf_utils import extract_text

from .chunking import semantic_chunk

from .embedding_utils import embedding_model

from .faiss_utils import add_document

from .bm25_utils import build_bm25

from .faiss_utils import documents


chunk_counter = 0


def ingest_document(pdf_path, source, department, document_type):

    global chunk_counter

    text = extract_text(pdf_path)

    chunks = semantic_chunk(text)

    for chunk in chunks:

        embedding = embedding_model.encode(chunk)

        chunk_counter += 1

        doc_object = {

            "chunk_id": chunk_counter,

            "chunk": chunk,

            "source": source,

            "department": department,

            "document_type": document_type,

            "upload_date": str(datetime.now()),

            "embedding": embedding
        }

        add_document(doc_object)

    build_bm25(documents)