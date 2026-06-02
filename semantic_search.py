import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
df = pd.read_csv("dataset.csv")

# Load embedding model
model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

# Generate embeddings
embeddings = model.encode(
    df["complaint"].tolist()
)

# User query
query = input("Enter complaint: ")

query_embedding = model.encode([query])

# Similarity
scores = cosine_similarity(
    query_embedding,
    embeddings
)

# Top 5 results
top_indices = scores[0].argsort()[-5:][::-1]

print("\nSemantic Search Results:\n")

for idx in top_indices:
    print(
        df.iloc[idx]["complaint"],
        "|",
        df.iloc[idx]["category"]
    )