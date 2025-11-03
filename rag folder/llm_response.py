import google.generativeai as genai
import os
from dotenv import load_dotenv

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

def get_llm_response(context, query):
    model = genai.GenerativeModel("gemini-1.5-flash")
    prompt = f"Context: {context}\n\nUser: {query}\n\nAnswer clearly and naturally:"
    response = model.generate_content(prompt)
    return response.text
