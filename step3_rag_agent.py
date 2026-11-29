import os
from dotenv import load_dotenv
import chromadb
from google import genai
from google.genai import types

# 1. Load environment variables (.env file containing GEMINI_API_KEY)
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found. Please set it in your .env file.")

client = genai.Client(api_key=api_key)

# 2. Read the Amharic company policy document
policy_file = "sample_policy.txt"
if not os.path.exists(policy_file):
    raise FileNotFoundError(f"Could not find {policy_file}. Make sure it is in the same folder.")

with open(policy_file, "r", encoding="utf-8") as f:
    raw_text = f.read()

# Split text into meaningful chunks (by double newline / paragraph)
chunks = [chunk.strip() for chunk in raw_text.split("\n\n") if chunk.strip()]
print(f"Loaded {len(chunks)} policy sections from {policy_file}.")

# 3. Initialize local ChromaDB (in-memory for testing)
chroma_client = chromadb.Client()
collection = chroma_client.get_or_create_collection(name="ethiopian_company_policy")

# 4. Generate embeddings using Gemini and store chunks in ChromaDB
def get_embedding(text: str) -> list[float]:
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
    )
    return response.embeddings[0].values

print("Indexing policy sections into ChromaDB...")
for idx, chunk in enumerate(chunks):
    embedding = get_embedding(chunk)
    collection.add(
        ids=[f"policy_sec_{idx}"],
        embeddings=[embedding],
        documents=[chunk]
    )
print("Indexing complete!\n")

# 5. RAG Query Function
def ask_policy_agent(question: str) -> str:
    query_embedding = get_embedding(question)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=2
    )
    retrieved_docs = results["documents"][0]
    context = "\n---\n".join(retrieved_docs)

    system_instruction = (
        "You are a helpful Ethiopian company customer support and policy agent. "
        "Answer the user's question ONLY using the provided company policy context. "
        "If the answer is not contained in the context, politely state in Amharic that "
        "you do not have that information. Respond clearly in Amharic."
    )

    prompt = f"""Company Policy Context:
{context}

Customer Question:
{question}

Answer (in Amharic):"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.2,
        )
    )
    return response.text

# 6. Interactive Loop & Example Test
if __name__ == "__main__":
    sample_question = "የስራ ሰዓታችሁ ከስንት እስከ ስንት ነው? ቅዳሜ ትሰራላችሁ?"
    print(f"Sample Question: {sample_question}")
    print(f"Agent Answer:\n{ask_policy_agent(sample_question)}\n")
    print("-" * 50)

    while True:
        user_q = input("ጥያቄዎን ያስገቡ (ለመውጣት 'exit' ብለው ይጻፉ): ").strip()
        if user_q.lower() in ["exit", "quit", "q"]:
            break
        if not user_q:
            continue
        answer = ask_policy_agent(user_q)
        print(f"\nAgent መልስ:\n{answer}\n")