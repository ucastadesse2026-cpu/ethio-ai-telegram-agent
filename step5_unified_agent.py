import os
import json
import glob
import urllib.request
from typing import TypedDict, Literal
from dotenv import load_dotenv
import chromadb
from pypdf import PdfReader
from google import genai
from google.genai import types
from langgraph.graph import StateGraph, START, END

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY not found. Please check your .env file.")

client = genai.Client(api_key=api_key)
MODEL_NAME = "gemini-3.5-flash-lite"

chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="ethiopian_company_policy")

def get_embedding(text: str) -> list[float]:
    res = client.models.embed_content(model="gemini-embedding-001", contents=text)
    return res.embeddings[0].values

def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        start += chunk_size - overlap
    return [c for c in chunks if c]

def index_knowledge_base():
    os.makedirs("docs", exist_ok=True)
    existing_ids = set(collection.get()["ids"])

    if os.path.exists("sample_policy.txt"):
        with open("sample_policy.txt", "r", encoding="utf-8") as f:
            sections = [c.strip() for c in f.read().split("\n\n") if c.strip()]
        for idx, chunk in enumerate(sections):
            doc_id = f"sample_policy_{idx}"
            if doc_id not in existing_ids:
                collection.add(ids=[doc_id], embeddings=[get_embedding(chunk)], documents=[chunk])

    for file_path in glob.glob("docs/*"):
        filename = os.path.basename(file_path)
        full_text = ""
        if file_path.lower().endswith(".pdf"):
            reader = PdfReader(file_path)
            full_text = "\n".join(page.extract_text() or "" for page in reader.pages)
        elif file_path.lower().endswith(".txt"):
            with open(file_path, "r", encoding="utf-8") as f:
                full_text = f.read()

        if full_text.strip():
            chunks = chunk_text(full_text)
            for idx, chunk in enumerate(chunks):
                doc_id = f"{filename}_{idx}"
                if doc_id not in existing_ids:
                    collection.add(ids=[doc_id], embeddings=[get_embedding(chunk)], documents=[chunk])
            print(f"Indexed document: {filename} ({len(chunks)} chunks)")

index_knowledge_base()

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

class UnifiedAgentState(TypedDict):
    user_query: str
    route: Literal["POLICY_RAG", "FINANCE_TOOLS", "GENERAL_CHAT"]
    final_answer: str

def router_node(state: UnifiedAgentState) -> dict:
    prompt = f"""Classify the user's intent into ONE category:
- POLICY_RAG: Questions about company policies, working hours, returns, warranties, or uploaded PDF/text documents.
- FINANCE_TOOLS: Questions about currency exchange rates (USD, CNY, ETB) or tax/VAT calculations.
- GENERAL_CHAT: Greetings, general business advice, or anything else.

User message: "{state['user_query']}"
Reply with ONLY the category name."""

    res = client.models.generate_content(model=MODEL_NAME, contents=prompt)
    decision = res.text.strip().upper()
    if "POLICY" in decision:
        route = "POLICY_RAG"
    elif "FINANCE" in decision:
        route = "FINANCE_TOOLS"
    else:
        route = "GENERAL_CHAT"
    return {"route": route}

def rag_node(state: UnifiedAgentState) -> dict:
    q_emb = get_embedding(state["user_query"])
    results = collection.query(query_embeddings=[q_emb], n_results=4)
    context = "\n---\n".join(results["documents"][0]) if results["documents"] else ""

    res = client.models.generate_content(
        model=MODEL_NAME,
        contents=f"Context:\n{context}\n\nQuestion: {state['user_query']}",
        config=types.GenerateContentConfig(
            system_instruction=(
                "You are an Ethiopian business support agent. Answer ONLY from the provided context. "
                "If the answer is not in the context, politely state in Amharic that you don't have that info. "
                "Respond in clean Amharic."
            )
        ),
    )
    return {"final_answer": res.text}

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

def general_node(state: UnifiedAgentState) -> dict:
    res = client.models.generate_content(
        model=MODEL_NAME,
        contents=state["user_query"],
        config=types.GenerateContentConfig(
            system_instruction="You are a polite, helpful Ethiopian AI business assistant. Respond clearly in Amharic."
        ),
    )
    return {"final_answer": res.text}

workflow = StateGraph(UnifiedAgentState)
workflow.add_node("router", router_node)
workflow.add_node("rag_agent", rag_node)
workflow.add_node("finance_agent", finance_tool_node)
workflow.add_node("general_agent", general_node)

workflow.add_edge(START, "router")
workflow.add_conditional_edges(
    "router",
    lambda s: s["route"],
    {"POLICY_RAG": "rag_agent", "FINANCE_TOOLS": "finance_agent", "GENERAL_CHAT": "general_agent"},
)
workflow.add_edge("rag_agent", END)
workflow.add_edge("finance_agent", END)
workflow.add_edge("general_agent", END)

unified_app = workflow.compile()
