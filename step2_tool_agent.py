import os
import json
import urllib.request
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY not found. Please check your .env file.")

client = genai.Client(api_key=api_key)

# 1. Live Tool: Fetches real-time exchange rates from the internet
def get_exchange_rate(base_currency: str = "USD", target_currency: str = "ETB") -> str:
    """Fetches the live exchange rate between two currencies (e.g., USD to ETB)."""
    base = base_currency.upper().strip()
    target = target_currency.upper().strip()
    url = f"https://open.er-api.com/v6/latest/{base}"
    try:
        with urllib.request.urlopen(url, timeout=10) as response:
            data = json.loads(response.read().decode("utf-8"))
            if data.get("result") == "success" and target in data["rates"]:
                rate = data["rates"][target]
                return f"Live rate: 1 {base} = {rate:.2f} {target}"
            return f"Could not find rate for {base} to {target}."
    except Exception as e:
        return f"Error fetching live rate: {e}"

# 2. Math Tool: Calculates tax accurately
def calculate_import_tax(amount_etb: float, tax_rate_percent: float = 15.0) -> float:
    """Calculates total amount including tax in ETB."""
    return amount_etb + (amount_etb * (tax_rate_percent / 100.0))

# 3. Run Agent using Chat (avoids the AFC warning you saw earlier)
def run_tool_agent(prompt: str) -> str:
    chat = client.chats.create(
        model="gemini-3.5-flash-lite",
        config=types.GenerateContentConfig(
            system_instruction=(
                "You are a helpful Ethiopian business and finance assistant. "
                "Use the provided tools to fetch live currency rates or calculate taxes. "
                "Provide the final answer clearly in Amharic."
            ),
            tools=[get_exchange_rate, calculate_import_tax],
            temperature=0.2,
        ),
    )
    response = chat.send_message(prompt)
    return response.text

if __name__ == "__main__":
    user_query = "የዛሬው የUSD ወደ ETB የቀጥታ ምንዛሬ ስንት ነው? እንዲሁም 50,000 ብር እቃ ብገዛ ከ15% ታክስ ጋር ጠቅላላ ስንት እከፍላለሁ?"
    print("ጥያቄ:", user_query)
    print("\nAgent መልስ:\n", run_tool_agent(user_query))