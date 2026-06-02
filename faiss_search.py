import pandas as pd
import numpy as np
import faiss

from sentence_transformers import SentenceTransformer

df = pd.read_csv("dataset.csv")

model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(df["complaint"].tolist())
embeddings = np.array(embeddings, dtype = "float32")
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

query = input("Enter compliant: ")
query_embedding = model.encode([query])
query_embedding = np.array(query_embedding, dtype="float32")

distances, indices = index.search(query_embedding, 5)

print("\nFAISS Results:\n")

for idx in indices[0]:
    print(df.iloc[idx]["complaint"], "|", df.iloc[idx]["category"])
