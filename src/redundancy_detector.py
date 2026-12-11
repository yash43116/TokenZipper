import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def detect_redundancy(pages):

    all_text = "\n".join(page["text"] for page in pages)

    # 1. Split text into sentences
    sentences = re.split(r'(?<=[.!?])\s+', all_text)

    sentences = [
        re.sub(r'\s+', ' ', sentence).strip()
        for sentence in sentences
        if len(sentence.split()) >= 4
    ]

    if len(sentences) < 2:
        return []

    # 2. Convert sentences into TF-IDF vectors
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(sentences)

    # 3. Calculate sentence similarity
    similarity_matrix = cosine_similarity(tfidf_matrix)

    # 4. Identify similar sentence pairs
    similar_pairs = []

    for i in range(len(sentences)):
        for j in range(i + 1, len(sentences)):

            score = similarity_matrix[i][j]

            if score >= 0.60:
                similar_pairs.append({
                    "sentence_1": sentences[i],
                    "sentence_2": sentences[j],
                    "similarity": round(float(score), 3)
                })

    return similar_pairs







