import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

# 1. Load API key from .env file
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found. Please check your .env file.")

client = genai.Client(api_key=api_key)

def ask_assistant(question: str) -> str:
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=question,
        config=types.GenerateContentConfig(
            system_instruction="You are a helpful AI engineering mentor. Respond clearly and politely in Amharic.",
            temperature=0.5,
        ),
    )
    return response.text

if __name__ == "__main__":
    question = "ሰላም! እኔ በቻይና የPhD ተማሪ ነኝ። ወደ ኢትዮጵያ ስመለስ AI Agent በመጠቀም ምን አይነት ጠቃሚ የቴክኖሎጂ ስራዎችን መስራት እችላለሁ?"
    print("ጥያቄ:", question)
    print("\nመልስ:\n", ask_assistant(question))