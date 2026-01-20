import os
import json
from datetime import date
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langgraph.store.memory import InMemoryStore

# LOAD ENV
load_dotenv()

# INIT LLM (GROQ)
llm = ChatGroq(
    model_name="llama-3.3-70b-versatile",
    temperature=0
)

# SIMPLE EMBEDDING FOR STORE
def embed(texts: list[str]) -> list[list[float]]:
    return [[float(len(t)), float(len(t))] for t in texts]

# LANGGRAPH STRUCTURED MEMORY STORE
store = InMemoryStore(index={"embed": embed, "dims": 2})

def get_namespace(user_id: str):
    return (user_id, "healthcare-assistant")

# SIMPLE CONVERSATION MEMORY (per user)
user_chat_memory = {}

def get_chat_memory(user_id: str):
    if user_id not in user_chat_memory:
        user_chat_memory[user_id] = []
    return user_chat_memory[user_id]

# CLEAN JSON FROM GROQ OUTPUT
def clean_json(text: str):
    text = text.replace("```json", "").replace("```", "").strip()
    try:
        return json.loads(text)
    except:
        return {}

# STEP 1 — EXTRACT FACTS (for structured memory)
def extract_facts(user_text: str):
    prompt = f"""
    Extract key medical facts in valid JSON (no markdown).
    Include: symptoms, duration, conditions, medications, labs if present.
    If nothing relevant, return {{}}.

    Text: {user_text}
    """
    response = llm.invoke(prompt)
    return clean_json(response.content)

# STEP 2 — STORE FACTS IN InMemoryStore
def store_patient_memory(user_id: str, facts: dict, user_text: str):
    if not facts:
        return

    namespace = get_namespace(user_id)

    memory_item = {
        "date": str(date.today()),
        "user_message": user_text,
        "facts": facts
    }

    memory_id = f"visit-{date.today()}-{len(user_text)}"
    store.put(namespace, memory_id, memory_item)

# STEP 3 — RETRIEVE ALL STRUCTURED MEMORIES
def get_all_memories(user_id: str):
    namespace = get_namespace(user_id)
    return store.search(namespace, filter={}, query="health")

# STEP 4 — BUILD FULL CONTEXT (CHAT + STRUCTURED)
def build_full_context(user_id: str, user_message: str):
    chat_history = get_chat_memory(user_id)
    structured_memories = get_all_memories(user_id)

    # Format chat history
    chat_text = ""
    for entry in chat_history[-10:]:  # Last 10 exchanges
        chat_text += f"User: {entry['user']}\nBot: {entry['bot']}\n\n"

    context = f"""
    USER MESSAGE:
    {user_message}

    --- CHAT HISTORY (Recent Conversation) ---
    {chat_text if chat_text else "No previous conversation"}

    --- STORED PATIENT FACTS (InMemoryStore) ---
    {structured_memories}
    """

    return context

# STEP 5 — GENERATE RESPONSE USING BOTH MEMORIES
def generate_response(user_id: str, user_message: str):
    context = build_full_context(user_id, user_message)

    prompt = f"""
    You are a friendly healthcare assistant.
    Use BOTH the chat history and the stored patient facts
    to answer helpfully and consistently.

    {context}
    """

    return llm.invoke(prompt).content

# STEP 6 — SAVE CHAT INTO CONVERSATION MEMORY
def save_chat(user_id: str, user_message: str, bot_reply: str):
    memory = get_chat_memory(user_id)
    memory.append({
        "user": user_message,
        "bot": bot_reply
    })

# END-TO-END PIPELINE
def handle_chat(user_id: str, message: str):

    print("\n--- INTERNAL WORKFLOW START ---")

    # 1) Extract structured facts
    facts = extract_facts(message)
    print("Extracted facts:", facts)

    # 2) Store structured memory (InMemoryStore)
    store_patient_memory(user_id, facts, message)

    # 3) Show stored memories
    memories = get_all_memories(user_id)
    print("All stored structured memories:", memories)

    # 4) Generate reply using BOTH memories
    reply = generate_response(user_id, message)

    # 5) Save to conversation memory
    save_chat(user_id, message, reply)

    print("--- INTERNAL WORKFLOW END ---\n")
    return reply

# INTERACTIVE DEMO
if __name__ == "__main__":

    print("GROQ + CONVERSATION MEMORY + InMemoryStore DEMO")
    print("Type 'exit' to stop.\n")

    user_id = input("Enter user_id (e.g., user_1): ")

    while True:
        msg = input("\nPatient: ")

        if msg.lower() == "exit":
            break

        bot_reply = handle_chat(user_id, msg)
        print("\nCareBot:", bot_reply)