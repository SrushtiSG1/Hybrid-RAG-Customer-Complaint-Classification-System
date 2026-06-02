import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
df = pd.read_csv("dataset.csv")

# Convert complaints to vectors
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(df["complaint"])

# User query
query = input("Enter complaint: ")

# Convert query to vector
query_vector = vectorizer.transform([query])

# Calculate similarity
similarity_scores = cosine_similarity(
    query_vector,
    tfidf_matrix
)

# Get top 5 results
top_indices = similarity_scores[0].argsort()[-5:][::-1]

print("\nTop Matching Complaints:\n")

for idx in top_indices:
    print(
        df.iloc[idx]["complaint"],
        "|",
        df.iloc[idx]["category"]
    )