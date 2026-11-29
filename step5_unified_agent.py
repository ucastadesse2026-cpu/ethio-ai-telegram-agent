import os
import json
import urllib.request
from typing import TypedDict, Literal
from dotenv import load_dotenv
import chromadb
from google import genai
from google.genai import types
from langgraph.graph import StateGraph, START, END

# 1. Load API key
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY not found. Please check your .env file.")

client = genai.Client(api_key=api_key)
MODEL_NAME = "gemini-3.5-flash-lite"

# 2. Initialize Persistent ChromaDB (saves vectors to ./chroma_db on disk)
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="ethiopian_company_policy")

def get_embedding(text: str) -> list[float]:
    res = client.models.embed_content(model="gemini-embedding-001", contents=text)
    return res.embeddings[0].values

# Index sample_policy.txt ONLY if the persistent database is currently empty
if collection.count() == 0 and os.path.exists("sample_policy.txt"):
    print("First-time setup: Indexing sample_policy.txt into persistent ./chroma_db...")
    with open("sample_policy.txt", "r", encoding="utf-8") as f:
        chunks = [c.strip() for c in f.read().split("\n\n") if c.strip()]
    for idx, chunk in enumerate(chunks):
        collection.add(
            ids=[f"policy_{idx}"],
            embeddings=[get_embedding(chunk)],
            documents=[chunk],
        )
    print(f"Indexed {len(chunks)} sections permanently!\n")

# 3. Define Live Business Tools
def get_live_exchange_rate(base_currency: str = "USD", target_currency: str = "ETB") -> str:
    """Fetches real-time exchange rates (e.g., USD to ETB or CNY to ETB)."""
    base, target = base_currency.upper().strip(), target_currency.upper().strip()
    url = f"https://open.er-api.com/v6/latest/{base}"
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if data.get("result") == "success" and target in data["rates"]:
                rate = data["rates"][target]
                updated = data.get("time_last_update_utc", "today")
                return f"1 {base} = {rate:.2f} {target} (Last updated: {updated})"
            return f"Rate unavailable for {base} to {target}."
    except Exception as e:
        return f"Live rate lookup failed: {e}"

def calculate_total_with_vat(amount_etb: float, vat_percent: float = 15.0) -> float:
    """Calculates total price in ETB including VAT/tax."""
    return amount_etb + (amount_etb * (vat_percent / 100.0))

# 4. Define LangGraph State
class UnifiedAgentState(TypedDict):
    user_query: str
    route: Literal["POLICY_RAG", "FINANCE_TOOLS", "GENERAL_CHAT"]
    final_answer: str

# 5. Node 1: Smart Intent Router
def router_node(state: UnifiedAgentState) -> dict:
    prompt = f"""Classify the user's intent into exactly ONE of these three categories:
- POLICY_RAG: Questions about company working hours, return/refund policies, delivery, warranties, or store rules.
- FINANCE_TOOLS: Questions about currency exchange rates (USD, CNY, ETB) or tax/VAT price calculations.
- GENERAL_CHAT: Greetings, general business advice, or anything else.

User message: "{state['user_query']}"
Reply with ONLY the category name (POLICY_RAG, FINANCE_TOOLS, or GENERAL_CHAT)."""

    res = client.models.generate_content(model=MODEL_NAME, contents=prompt)
    decision = res.text.strip().upper()
    if "POLICY" in decision:
        route = "POLICY_RAG"
    elif "FINANCE" in decision:
        route = "FINANCE_TOOLS"
    else:
        route = "GENERAL_CHAT"
    print(f"-> [Router] መንገድ ተመርጧል: {route}")
    return {"route": route}

# 6. Node 2A: Policy RAG Specialist
def rag_node(state: UnifiedAgentState) -> dict:
    q_emb = get_embedding(state["user_query"])
    results = collection.query(query_embeddings=[q_emb], n_results=3)
    context = "\n---\n".join(results["documents"][0]) if results["documents"] else ""

    prompt = f"""Company Policy Context:
{context}

Customer Question: {state['user_query']}"""

    res = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=(
                "You are an Ethiopian company customer support agent. Answer ONLY from the provided context. "
                "If the answer is not in the context, politely state in Amharic that you don't have that info. "
                "Respond in clean Amharic."
            )
        ),
    )
    return {"final_answer": res.text}

# 7. Node 2B: Live Finance & Tax Tool Specialist
def finance_tool_node(state: UnifiedAgentState) -> dict:
    chat = client.chats.create(
        model=MODEL_NAME,
        config=types.GenerateContentConfig(
            system_instruction=(
                "You are an Ethiopian business finance assistant. Use your tools to fetch live exchange rates "
                "or calculate VAT/taxes, then explain the result clearly in Amharic."
            ),
            tools=[get_live_exchange_rate, calculate_total_with_vat],
        ),
    )
    res = chat.send_message(state["user_query"])
    return {"final_answer": res.text}

# 8. Node 2C: General Amharic Assistant
def general_node(state: UnifiedAgentState) -> dict:
    res = client.models.generate_content(
        model=MODEL_NAME,
        contents=state["user_query"],
        config=types.GenerateContentConfig(
            system_instruction="You are a polite, helpful Ethiopian AI business assistant. Respond clearly in Amharic."
        ),
    )
    return {"final_answer": res.text}

# 9. Build Conditional Graph
workflow = StateGraph(UnifiedAgentState)
workflow.add_node("router", router_node)
workflow.add_node("rag_agent", rag_node)
workflow.add_node("finance_agent", finance_tool_node)
workflow.add_node("general_agent", general_node)

workflow.add_edge(START, "router")
workflow.add_conditional_edges(
    "router",
    lambda s: s["route"],
    {
        "POLICY_RAG": "rag_agent",
        "FINANCE_TOOLS": "finance_agent",
        "GENERAL_CHAT": "general_agent",
    },
)
workflow.add_edge("rag_agent", END)
workflow.add_edge("finance_agent", END)
workflow.add_edge("general_agent", END)

unified_app = workflow.compile()

# 10. Interactive Test Console
if __name__ == "__main__":
    print("=== የተዋሃደ የኢትዮጵያ AI ቢዝነስ ረዳት (Unified Agent) ዝግጁ ነው ===\n")
    while True:
        q = input("ጥያቄዎን ያስገቡ (ለመውጣት 'exit' ይጻፉ): ").strip()
        if q.lower() in ["exit", "quit", "q"]:
            break
        if not q:
            continue
        output = unified_app.invoke({"user_query": q, "route": "GENERAL_CHAT", "final_answer": ""})
        print(f"\nመልስ:\n{output['final_answer']}\n" + "-" * 50)