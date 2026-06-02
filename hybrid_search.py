import pandas as pd
import numpy as np
import faiss

from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
df = pd.read_csv("dataset.csv")

# --------------------
# TF-IDF
# --------------------

vectorizer = TfidfVectorizer()

tfidf_matrix = vectorizer.fit_transform(
    df["complaint"]
)

# --------------------
# Semantic Search
# --------------------

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

embeddings = model.encode(
    df["complaint"].tolist()
)

embeddings = np.array(
    embeddings,
    dtype="float32"
)

dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(
    dimension
)

index.add(embeddings)

# --------------------
# User Query
# --------------------

query = input("Enter complaint: ")

# TF-IDF score
query_vector = vectorizer.transform(
    [query]
)

tfidf_scores = cosine_similarity(
    query_vector,
    tfidf_matrix
)[0]

# Semantic score

query_embedding = model.encode(
    [query]
)

query_embedding = np.array(
    query_embedding,
    dtype="float32"
)

distances, indices = index.search(
    query_embedding,
    len(df)
)

semantic_scores = np.zeros(len(df))

for rank, idx in enumerate(indices[0]):
    semantic_scores[idx] = 1 - (
        rank / len(df)
    )

# Hybrid score

final_scores = (
    0.5 * tfidf_scores
    + 0.5 * semantic_scores
)

top_indices = final_scores.argsort()[-5:][::-1]

print("\nHybrid Search Results:\n")

for idx in top_indices:
    print(
        df.iloc[idx]["complaint"],
        "|",
        df.iloc[idx]["category"]
    )