import re

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# Load pretrained sentence embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


def detect_semantic_redundancy(pages, threshold=0.75):

    all_text = "\n".join(page["text"] for page in pages)

    # 1. Split text into sentences
    sentences = re.split(r'(?<=[.!?])\s+', all_text)

    sentences = [
    re.sub(r'\s+', ' ', sentence).strip()
    for sentence in sentences
    if (
        len(sentence.split()) >= 4
        and sum(char.isalpha() for char in sentence) / len(sentence) >= 0.50
    )
]

    if len(sentences) < 2:
        return []

    # 2. Generate sentence embeddings
    embeddings = model.encode(
        sentences,
        convert_to_numpy=True,
        show_progress_bar=True
    )

    # 3. Calculate semantic similarity
    similarity_matrix = cosine_similarity(embeddings)

    # 4. Identify semantically similar sentence pairs
    similar_pairs = []

    for i in range(len(sentences)):
        for j in range(i + 1, len(sentences)):

            score = similarity_matrix[i][j]

            if score >= threshold:
                similar_pairs.append({
                    "sentence_1": sentences[i],
                    "sentence_2": sentences[j],
                    "similarity": round(float(score), 3)
                })

    return similar_pairs