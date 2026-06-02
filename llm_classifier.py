import google.generativeai as genai
import os

genai.configure(
    api_key= os.getenv("GEMINI_API_KEY")
)

model = genai.GenerativeModel(
    "gemini-2.5-flash"
)

query = input("Enter Complaint: ")

prompt = f"""
Classify the customer complaint.

Complaint:
{query}

Return ONLY valid JSON:

{{
    "category":"",
    "priority":"",
    "sentiment":"",
    "suggested_action":""
}}
"""

response = model.generate_content(prompt)

print(response.text)