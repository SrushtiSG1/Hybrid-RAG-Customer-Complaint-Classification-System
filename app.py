import streamlit as st
import pandas as pd
import numpy as np
import faiss
import json
import os

from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import google.generativeai as genai

GEMINI_API_KEY = "YOUR_API_KEY_HERE"

genai.configure(api_key= os.getenv("GEMINI_API_KEY"))

model_llm = genai.GenerativeModel(
    "gemini-2.5-flash"
)

df = pd.read_csv("dataset.csv")

vectorizer = TfidfVectorizer()

tfidf_matrix = vectorizer.fit_transform(
    df["complaint"]
)

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

embeddings = embedding_model.encode(
    df["complaint"].tolist()
)

embeddings = np.array(
    embeddings,
    dtype="float32"
)

# FAISS INDEX
dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

index.add(embeddings)

# HYBRID RETRIEVAL
def hybrid_search(query, top_k=5):

    query_vector = vectorizer.transform(
        [query]
    )

    tfidf_scores = cosine_similarity(
        query_vector,
        tfidf_matrix
    )[0]

    query_embedding = embedding_model.encode(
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

    semantic_scores = np.zeros(
        len(df)
    )

    for rank, idx in enumerate(indices[0]):
        semantic_scores[idx] = (
            1 - rank / len(df)
        )

    hybrid_scores = (
        0.5 * tfidf_scores
        + 0.5 * semantic_scores
    )

    top_indices = hybrid_scores.argsort()[-top_k:][::-1]

    retrieved = []

    for idx in top_indices:

        retrieved.append({
            "complaint": df.iloc[idx]["complaint"],
            "category": df.iloc[idx]["category"],
            "priority": df.iloc[idx]["priority"]
        })

    return retrieved


# GEMINI CLASSIFICATION

def classify_complaint(
    query,
    retrieved_docs
):

    context = "\n".join(
        [doc["complaint"] for doc in retrieved_docs]
    )

    prompt = f"""
You are a customer complaint classifier.

Complaint:
{query}

Relevant Similar Complaints:
{context}

Return ONLY valid JSON.

{{
    "category":"",
    "priority":"",
    "sentiment":"",
    "suggested_action":""
}}
"""

    response = model_llm.generate_content(
        prompt
    )

    return response.text


# =========================
# STREAMLIT UI
# =========================

st.set_page_config(
    page_title="Hybrid RAG Complaint Classifier",
    layout="wide"
)

st.title(
    "Hybrid RAG Customer Complaint Classifier"
)

st.markdown(
    """
TF-IDF + Semantic Search + FAISS + Gemini
"""
)

query = st.text_area(
    "Enter Customer Complaint",
    height=150
)

if st.button("Analyze Complaint"):

    if not query.strip():

        st.warning(
            "Please enter a complaint."
        )

    else:

        with st.spinner(
            "Retrieving relevant complaints..."
        ):

            retrieved_docs = hybrid_search(
                query
            )

        st.subheader(
            "Retrieved Complaints"
        )

        for i, doc in enumerate(
            retrieved_docs,
            start=1
        ):

            st.write(
                f"{i}. {doc['complaint']}"
            )

            st.caption(
                f"Category: {doc['category']} | Priority: {doc['priority']}"
            )

        with st.spinner(
            "Generating classification..."
        ):

            result = classify_complaint(
                query,
                retrieved_docs
            )

        st.subheader(
            "LLM Classification"
        )

        try:

            parsed = json.loads(
                result
            )

            st.json(parsed)

        except:

            st.code(
                result,
                language="json"
            )