import os
import json
from datetime import date, datetime
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langgraph.store.memory import InMemoryStore
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# LOAD ENV
load_dotenv()

# INIT LLM (GROQ)
llm = ChatGroq(
    model_name="llama-3.3-70b-versatile",
    temperature=0
)

# LCEL PARSERS
parser = StrOutputParser()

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

# 🏥 LAB VALUE INTERPRETATION
LAB_RANGES = {
    "HbA1c": {
        "normal": (0, 5.7, "Normal - no diabetes"),
        "prediabetes": (5.7, 6.5, "Prediabetes - monitor closely"),
        "controlled": (6.5, 7.0, "Diabetes - target range"),
        "fair": (7.0, 8.0, "Fair control - discuss with doctor"),
        "poor": (8.0, 9.0, "Poor control - needs adjustment"),
        "very_poor": (9.0, 100, "Very poor control - urgent attention needed")
    },
    "glucose": {
        "low": (0, 70, "Low - risk of hypoglycemia"),
        "normal": (70, 100, "Normal fasting glucose"),
        "prediabetes": (100, 126, "Prediabetes range"),
        "diabetes": (126, 300, "Diabetes range - needs management")
    }
}

def interpret_lab_value(test_name: str, value: float):
    """Interpret lab values and determine clinical significance"""
    if test_name not in LAB_RANGES:
        return {"status": "unknown", "interpretation": "Unknown test", "risk": "MODERATE"}
    
    ranges = LAB_RANGES[test_name]
    for status, (low, high, interpretation) in ranges.items():
        if low <= value < high:
            # Determine risk based on status
            if status in ["very_poor", "diabetes"] or "urgent" in interpretation:
                risk = "HIGH"
            elif status in ["poor", "fair", "prediabetes"] or "discuss" in interpretation:
                risk = "MODERATE"
            else:
                risk = "LOW"
            
            return {
                "status": status,
                "interpretation": interpretation,
                "risk": risk,
                "value": value
            }
    
    return {"status": "abnormal", "interpretation": "Out of range", "risk": "MODERATE"}

# 🧠 HELPER: GET MEDICAL CONTEXT
def get_medical_context(user_id: str):
    """Extract relevant medical context from stored memories"""
    memories = get_all_memories(user_id)
    
    conditions = []
    medications = []
    labs = {}
    recent_symptoms = []
    
    if memories:
        for mem in memories:
            facts = mem.value.get('facts', {})
            
            # Collect conditions
            if 'conditions' in facts:
                if isinstance(facts['conditions'], list):
                    conditions.extend(facts['conditions'])
                else:
                    conditions.append(facts['conditions'])
            
            # Collect medications
            if 'medications' in facts:
                if isinstance(facts['medications'], list):
                    medications.extend(facts['medications'])
            
            # Collect lab results
            if 'labs' in facts:
                labs.update(facts['labs'])
            
            # Collect recent symptoms
            if 'symptoms' in facts:
                if isinstance(facts['symptoms'], list):
                    recent_symptoms.extend(facts['symptoms'])
    
    return {
        "conditions": list(set(conditions)),
        "medications": list(set(medications)),
        "labs": labs,
        "recent_symptoms": list(set(recent_symptoms))
    }

# 🧠 LCEL MULTI-STEP HEALTHCARE CHAIN (ENHANCED)

# STEP 1 — Enhanced Symptom Extraction Chain
symptom_prompt = PromptTemplate(
    input_variables=["user_input", "medical_context"],
    template="""
Extract key symptoms and medical indicators from the patient message.
Include: symptoms, lab abnormalities, concerning values, medical conditions mentioned.

Patient message: {user_input}

Medical context (for reference):
{medical_context}

Instructions:
- For lab results, extract the test name and value
- For symptoms, list them clearly
- If the message is a greeting or non-medical, return "none"
- Return as comma-separated list or "none"

Examples:
- "I have headache and fever" → "headache, fever"
- "My HbA1c is 8.2" → "HbA1c: 8.2"
- "Hello" → "none"
"""
)
symptom_chain = symptom_prompt | llm | parser

# STEP 2 — Enhanced Risk Assessment Chain
risk_prompt = PromptTemplate(
    input_variables=["symptoms", "medical_context", "lab_interpretation"],
    template="""
Based on ALL available information, classify the overall health risk level.

CURRENT SYMPTOMS/FINDINGS: {symptoms}

MEDICAL CONTEXT:
{medical_context}

LAB INTERPRETATION:
{lab_interpretation}

Risk Classification Rules:
- HIGH: Emergency symptoms, very abnormal labs, urgent care needed
- MODERATE: Concerning symptoms lasting >1 week, abnormal labs, chronic disease complications
- LOW: Mild symptoms, routine check-up, normal values

Consider:
1. Symptom severity and duration
2. Abnormal lab values (HbA1c >8.0, very high/low glucose, etc.)
3. Combination of chronic conditions + new symptoms
4. Overall clinical picture

Return ONLY: LOW, MODERATE, or HIGH
"""
)
risk_chain = risk_prompt | llm | parser

# STEP 3 — Action Recommendation Chain (Enhanced)
action_prompt = PromptTemplate(
    input_variables=["risk_level", "symptoms", "medical_context"],
    template="""
Provide clear, concise next steps (max 3-4 sentences).

Risk Level: {risk_level}
Symptoms/Findings: {symptoms}
Medical Context: {medical_context}

Guidelines:
- Be concise and actionable
- Prioritize by urgency
- Use simple language
- Include timeframe for action
"""
)
action_chain = action_prompt | llm | parser

# FULL SEQUENTIAL CHAIN → Enhanced with context
def run_health_pipeline(user_input: str, user_id: str):
    """Enhanced pipeline with medical context"""
    
    # Get medical context
    medical_context = get_medical_context(user_id)
    context_str = f"""
Conditions: {', '.join(medical_context['conditions']) if medical_context['conditions'] else 'none'}
Medications: {', '.join(medical_context['medications']) if medical_context['medications'] else 'none'}
Recent Labs: {json.dumps(medical_context['labs']) if medical_context['labs'] else 'none'}
Recent Symptoms: {', '.join(medical_context['recent_symptoms']) if medical_context['recent_symptoms'] else 'none'}
""".strip()
    
    # Step 1: Extract symptoms with context
    try:
        symptoms = symptom_chain.invoke({
            "user_input": user_input,
            "medical_context": context_str
        }).strip()
    except Exception as e:
        print(f"⚠️  Symptom extraction failed: {e}")
        symptoms = "unknown"
    
    # Check for lab values and interpret them
    lab_interpretation = "No lab results in current message"
    detected_labs = {}
    
    # Simple lab detection (you can enhance this)
    if "hba1c" in user_input.lower():
        # Extract value
        import re
        match = re.search(r'(\d+\.?\d*)', user_input)
        if match:
            value = float(match.group(1))
            lab_result = interpret_lab_value("HbA1c", value)
            detected_labs["HbA1c"] = value
            lab_interpretation = f"HbA1c {value}: {lab_result['interpretation']} (Risk: {lab_result['risk']})"
    
    # Step 2: Risk assessment with full context
    try:
        risk_level = risk_chain.invoke({
            "symptoms": symptoms,
            "medical_context": context_str,
            "lab_interpretation": lab_interpretation
        }).strip()
    except Exception as e:
        print(f"⚠️  Risk assessment failed: {e}")
        risk_level = "MODERATE"  # Safe default
    
    # Step 3: Recommendations
    try:
        recommendation = action_chain.invoke({
            "risk_level": risk_level,
            "symptoms": symptoms,
            "medical_context": context_str
        }).strip()
    except Exception as e:
        print(f"⚠️  Recommendation generation failed: {e}")
        recommendation = "Please consult with your healthcare provider."
    
    return {
        "symptoms": symptoms,
        "risk_level": risk_level,
        "recommendation": recommendation,
        "detected_labs": detected_labs,
        "lab_interpretation": lab_interpretation
    }

# STEP 1 — EXTRACT FACTS (Enhanced with Chain Output)
def extract_facts(user_text: str, chain_result: dict):
    """Extract structured medical facts"""
    prompt = f"""
Extract key medical facts in valid JSON (no markdown).
Include: conditions, medications, labs, duration if present.
If nothing relevant, return {{}}.

Text: {user_text}

Return only valid JSON.
"""
    try:
        response = llm.invoke(prompt)
        facts = clean_json(response.content)
    except Exception as e:
        print(f"⚠️  Fact extraction failed: {e}")
        facts = {}
    
    # Merge with chain results
    if chain_result.get("symptoms") and chain_result["symptoms"] != "none":
        symptoms_list = [s.strip() for s in chain_result["symptoms"].split(",") if s.strip()]
        if symptoms_list:
            facts["symptoms"] = symptoms_list
    
    if chain_result.get("risk_level"):
        facts["risk_level"] = chain_result["risk_level"].strip()
    
    # Add detected labs
    if chain_result.get("detected_labs"):
        if "labs" not in facts:
            facts["labs"] = {}
        facts["labs"].update(chain_result["detected_labs"])
    
    return facts

# STEP 2 — STORE FACTS IN InMemoryStore (with validation)
def store_patient_memory(user_id: str, facts: dict, user_text: str):
    if not facts:
        return
    
    # Don't store if only risk_level with LOW value (from empty inputs)
    if len(facts) == 1 and facts.get("risk_level") == "LOW":
        return

    namespace = get_namespace(user_id)

    memory_item = {
        "date": str(date.today()),
        "timestamp": datetime.now().isoformat(),
        "user_message": user_text,
        "facts": facts
    }

    memory_id = f"visit-{datetime.now().timestamp()}"
    store.put(namespace, memory_id, memory_item)

# STEP 3 — RETRIEVE ALL STRUCTURED MEMORIES
def get_all_memories(user_id: str):
    namespace = get_namespace(user_id)
    return store.search(namespace, filter={}, query="health")

# STEP 4 — BUILD FULL CONTEXT (Enhanced)
def build_full_context(user_id: str, user_message: str, chain_result: dict):
    chat_history = get_chat_memory(user_id)
    structured_memories = get_all_memories(user_id)

    # Format chat history (last 5 for brevity)
    chat_text = ""
    for entry in chat_history[-5:]:
        chat_text += f"User: {entry['user']}\nBot: {entry['bot']}\n\n"

    # Get medical context summary
    medical_context = get_medical_context(user_id)

    context = f"""
USER MESSAGE:
{user_message}

--- MULTI-STEP ANALYSIS ---
Extracted Symptoms: {chain_result.get("symptoms", "none")}
Risk Level: {chain_result.get("risk_level", "N/A")}
Lab Interpretation: {chain_result.get("lab_interpretation", "none")}
Recommendation: {chain_result.get("recommendation", "N/A")}

--- MEDICAL HISTORY SUMMARY ---
Known Conditions: {', '.join(medical_context['conditions']) if medical_context['conditions'] else 'none'}
Current Medications: {', '.join(medical_context['medications']) if medical_context['medications'] else 'none'}
Recent Lab Results: {json.dumps(medical_context['labs']) if medical_context['labs'] else 'none'}
Previous Symptoms: {', '.join(medical_context['recent_symptoms'][-3:]) if medical_context['recent_symptoms'] else 'none'}

--- RECENT CONVERSATION (Last 5 exchanges) ---
{chat_text if chat_text else "No previous conversation"}
"""

    return context

# STEP 5 — GENERATE RESPONSE (Enhanced with brevity)
def generate_response(user_id: str, user_message: str, chain_result: dict):
    context = build_full_context(user_id, user_message, chain_result)

    prompt = f"""
You are a concise, friendly healthcare assistant.

Guidelines:
- Keep response to 3-4 short paragraphs maximum
- Lead with most important information
- Be empathetic but brief
- Use simple language (8th grade level)
- Provide clear, actionable next steps

Use ALL available information:
- Current symptoms/findings and risk assessment
- Medical history and context
- Recent conversation

{context}

Provide a clear, concise, helpful response:
"""

    try:
        return llm.invoke(prompt).content
    except Exception as e:
        print(f"⚠️  Response generation failed: {e}")
        return "I'm having trouble processing your request. Please try again or consult with a healthcare professional."

# STEP 6 — SAVE CHAT (with size limit)
def save_chat(user_id: str, user_message: str, bot_reply: str):
    memory = get_chat_memory(user_id)
    memory.append({
        "user": user_message,
        "bot": bot_reply,
        "timestamp": datetime.now().isoformat()
    })
    
    # Limit conversation buffer size
    MAX_CONVERSATION_LENGTH = 20
    if len(memory) > MAX_CONVERSATION_LENGTH:
        user_chat_memory[user_id] = memory[-MAX_CONVERSATION_LENGTH:]

# END-TO-END PIPELINE (Enhanced)
def handle_chat(user_id: str, message: str):
    
    # Handle empty/greeting messages
    if not message.strip():
        return "Hello! I'm your healthcare assistant. How can I help you today?"

    print("\n" + "="*60)
    print("INTERNAL WORKFLOW START")
    print("="*60)

    # STEP 1: Run enhanced pipeline with context
    print("\n[1/6] Running Multi-Step Chain Analysis...")
    chain_result = run_health_pipeline(message, user_id)
    print(f"   ✓ Symptoms: {chain_result.get('symptoms', 'N/A')}")
    print(f"   ✓ Risk Level: {chain_result.get('risk_level', 'N/A')}")
    if chain_result.get('lab_interpretation') != "No lab results in current message":
        print(f"   ✓ Lab Interpretation: {chain_result.get('lab_interpretation', 'N/A')}")
    print(f"   ✓ Recommendation: {chain_result.get('recommendation', 'N/A')[:50]}...")

    # STEP 2: Extract structured facts
    print("\n[2/6] Extracting Structured Facts...")
    facts = extract_facts(message, chain_result)
    print(f"   ✓ Extracted facts: {facts}")

    # STEP 3: Store structured memory
    print("\n[3/6] Storing in InMemoryStore...")
    store_patient_memory(user_id, facts, message)
    print("   ✓ Stored successfully")

    # STEP 4: Retrieve all stored memories
    print("\n[4/6] Retrieving Patient History...")
    memories = get_all_memories(user_id)
    print(f"   ✓ Found {len(memories) if memories else 0} memory entries")

    # STEP 5: Generate intelligent response
    print("\n[5/6] Generating Response with Full Context...")
    reply = generate_response(user_id, message, chain_result)
    print("   ✓ Response generated")

    # STEP 6: Save to conversation memory
    print("\n[6/6] Saving to Conversation Buffer...")
    save_chat(user_id, message, reply)
    print("   ✓ Conversation saved")

    print("\n" + "="*60)
    print("WORKFLOW COMPLETE")
    print("="*60 + "\n")
    
    return reply

# INTERACTIVE DEMO
if __name__ == "__main__":

    print("="*60)
    print("🏥 HEALTHCARE ASSISTANT WITH INTEGRATED MEMORY SYSTEM")
    print("="*60)
    print("\nFeatures:")
    print("  ✓ Context-Aware Multi-Step Chain Analysis")
    print("  ✓ Lab Value Interpretation (HbA1c, Glucose)")
    print("  ✓ Conversation Buffer Memory (Recent Context)")
    print("  ✓ InMemoryStore (Persistent Patient Facts)")
    print("  ✓ Enhanced Risk Assessment")
    print("\nType 'exit' to stop, 'history' to view memories\n")
    print("="*60)

    user_id = input("\nEnter user_id (e.g., user_1): ")

    while True:
        msg = input("\n🗣️  Patient: ")

        if msg.lower() == "exit":
            print("\n👋 Goodbye! Stay healthy!")
            break
            
        if msg.lower() == "history":
            print("\n📋 PATIENT HISTORY:")
            print("-" * 40)
            memories = get_all_memories(user_id)
            if memories:
                for i, mem in enumerate(memories, 1):
                    print(f"\n{i}. Date: {mem.value.get('date')}")
                    print(f"   Message: {mem.value.get('user_message')}")
                    print(f"   Facts: {mem.value.get('facts')}")
            else:
                print("No stored memories yet.")
            print("-" * 40)
            continue

        bot_reply = handle_chat(user_id, msg)
        print(f"\n🤖 CareBot: {bot_reply}")