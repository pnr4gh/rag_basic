from nltk.tokenize import sent_tokenize


def semantic_chunk(text, max_words=250, overlap=40):
    chunks = text.split("\n\n")

    cleaned_chunks = []

    for chunk in chunks:

        if len(chunk.split()) > 40:

            cleaned_chunks.append(chunk)

    return cleaned_chunks

'''
def semantic_chunk(text, max_words=250, overlap=40):

    sentences = sent_tokenize(text)

    chunks = []

    current_chunk = []

    current_length = 0

    for sentence in sentences:

        words = sentence.split()

        if current_length + len(words) > max_words:

            chunks.append(" ".join(current_chunk))

            overlap_chunk = []

            overlap_length = 0

            for prev_sentence in reversed(current_chunk):

                prev_words = prev_sentence.split()

                if overlap_length + len(prev_words) > overlap:
                    break

                overlap_chunk.insert(0, prev_sentence)

                overlap_length += len(prev_words)

            current_chunk = overlap_chunk

            current_length = overlap_length

        current_chunk.append(sentence)

        current_length += len(words)

    if current_chunk:

        chunks.append(" ".join(current_chunk))

    return chunks'''