import os
from typing import TypedDict
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY not found. Please check your .env file.")

# Removed temperature=0.3 to silence the fixed-sampling warning
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", google_api_key=api_key)

class AgentState(TypedDict):
    topic: str
    research_notes: str
    final_amharic_report: str

def extract_text(response) -> str:
    """Safely extracts clean string text from LangChain message content."""
    if hasattr(response, "text") and isinstance(response.text, str):
        return response.text
    if isinstance(response.content, list):
        return "".join(block.get("text", "") for block in response.content if isinstance(block, dict))
    return str(response.content)

def researcher_node(state: AgentState) -> dict:
    print("-> [Agent 1: Researcher] መረጃዎችን በመተንተን ላይ...")
    prompt = (
        f"You are a tech market analyst specializing in East Africa. "
        f"Provide 3 concise, practical bullet points on how to build a startup around: {state['topic']}. "
        f"Focus on local infrastructure, payment integration (like Telebirr/Chapa), and user adoption."
    )
    response = llm.invoke(prompt)
    return {"research_notes": extract_text(response)}

def writer_node(state: AgentState) -> dict:
    print("-> [Agent 2: Amharic Writer] ሪፖርቱን በአማርኛ በማዘጋጀት ላይ...")
    prompt = (
        f"You are a professional Ethiopian business writer. "
        f"Translate and adapt the following research notes into a clear, encouraging, and structured "
        f"business summary in Amharic. Use ONLY standard Amharic (Ethiopic script) and English technical terms—"
        f"do not include characters from any other languages:\n\n{state['research_notes']}"
    )
    response = llm.invoke(prompt)
    return {"final_amharic_report": extract_text(response)}

workflow = StateGraph(AgentState)
workflow.add_node("researcher", researcher_node)
workflow.add_node("writer", writer_node)
workflow.add_edge(START, "researcher")
workflow.add_edge("researcher", "writer")
workflow.add_edge("writer", END)
app = workflow.compile()

if __name__ == "__main__":
    result = app.invoke({
        "topic": "AI-powered agricultural advisory chatbot for Ethiopian farmers",
        "research_notes": "",
        "final_amharic_report": ""
    })
    print("\n================ የመጨረሻ ሪፖርት (በአማርኛ) ================\n")
    print(result["final_amharic_report"])