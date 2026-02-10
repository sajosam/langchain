import re
from datetime import datetime
from typing import Dict, List
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# SETUP
load_dotenv()

llm = ChatGroq(
    model_name="llama-3.3-70b-versatile",
    temperature=0
)

parser = StrOutputParser()

# MEMORY COMPONENTS

# ---- Short-term memory (conversation/session scoped)
conversation_memory: Dict[str, List[str]] = {}

# ---- Long-term memory (structured facts per user)
patient_memory: Dict[str, Dict] = {}

def get_conversation_memory(user_id: str) -> List[str]:
    return conversation_memory.setdefault(user_id, [])

def get_patient_memory(user_id: str) -> Dict:
    return patient_memory.setdefault(user_id, {
        "symptoms": [],
        "labs": {},
        "risk_history": [],
        "last_updated": None
    })

# STEP 1: NORMALIZE INPUT (LLM)
normalize_prompt = PromptTemplate.from_template(
    """
Normalize the following patient message into clear medical English.

Patient message:
{text}
"""
)
normalize_chain = normalize_prompt | llm | parser

# STEP 2: EXTRACT FACTS (LLM)
extract_prompt = PromptTemplate.from_template(
    """
Extract medical facts from the text.

Return in this format (plain text):
Symptoms: <comma-separated symptoms>
Labs: <lab-name value>

Text:
{text}
"""
)
extract_chain = extract_prompt | llm | parser

# STEP 3: TOOL — MEDICAL RULE ENGINE (DETERMINISTIC)
def interpret_hba1c(value: float) -> str:
    """
    Deterministic medical rule tool.
    """
    if value >= 8.0:
        return "HIGH"
    elif value >= 6.5:
        return "MODERATE"
    else:
        return "LOW"

# STEP 4: GENERATE CLINICAL SUMMARY (LLM)
summary_prompt = PromptTemplate.from_template(
    """
Using the information below, write a short, non-diagnostic clinical summary.
Use cautious language and general guidance only.

Extracted Facts:
{facts}

Risk Level:
{risk}

Write 3–4 sentences.
"""
)
summary_chain = summary_prompt | llm | parser

# STEP 5: SUPERVISOR REVIEW (LLM SAFETY LAYER)
supervisor_prompt = PromptTemplate.from_template(
    """
You are a clinical safety supervisor.

Review the response below and check for:
- Diagnosis or definitive medical claims
- Overconfident or absolute language
- Missing safety disclaimers

If SAFE, return:
APPROVED:
<original response>

If NOT SAFE, rewrite the response to be cautious and safe.

Response:
{response}
"""
)
supervisor_chain = supervisor_prompt | llm | parser

# PIPELINE ORCHESTRATOR (DETERMINISTIC)
def run_healthcare_pipeline(user_id: str, user_input: str) -> Dict:
    """
    Deterministic healthcare pipeline with memory + supervisor.
    """

    # ---- Short-term memory update
    convo = get_conversation_memory(user_id)
    convo.append(user_input)

    # ---- Step 1: Normalize
    normalized = normalize_chain.invoke({"text": user_input})

    # ---- Step 2: Extract facts
    extracted = extract_chain.invoke({"text": normalized})

    # ---- Parse extracted data
    symptoms = []
    labs = {}

    symptom_match = re.search(r"Symptoms:\s*(.*)", extracted)
    if symptom_match:
        symptoms = [s.strip() for s in symptom_match.group(1).split(",") if s.strip()]

    lab_match = re.search(r"HbA1c\s*(\d+\.?\d*)", extracted, re.IGNORECASE)
    hba1c_value = float(lab_match.group(1)) if lab_match else None
    if hba1c_value:
        labs["HbA1c"] = hba1c_value

    # ---- Step 3: Apply tool (rules)
    risk = interpret_hba1c(hba1c_value) if hba1c_value else "UNKNOWN"

    # ---- Long-term memory update (FACTS ONLY)
    patient = get_patient_memory(user_id)
    patient["symptoms"].extend([s for s in symptoms if s not in patient["symptoms"]])
    patient["labs"].update(labs)
    patient["risk_history"].append(risk)
    patient["last_updated"] = datetime.utcnow().isoformat()

    # ---- Step 4: Generate summary
    summary = summary_chain.invoke({
        "facts": extracted,
        "risk": risk
    })

    # ---- Step 5: Supervisor review
    reviewed_response = supervisor_chain.invoke({
        "response": summary
    })

    return {
        "normalized_text": normalized,
        "extracted_facts": extracted,
        "risk_level": risk,
        "final_response": reviewed_response,
        "patient_memory": patient
    }

# RUN INTERACTIVE DEMO
if __name__ == "__main__":
    print("\n🏥 Deterministic Healthcare Pipeline (With Memory + Supervisor)")
    print("=" * 60)

    user_id = input("Enter patient ID: ").strip()

    while True:
        message = input("\nPatient message (or 'exit'): ").strip()
        if message.lower() == "exit":
            break

        result = run_healthcare_pipeline(user_id, message)

        print("\n--- Risk Level ---")
        print(result["risk_level"])

        print("\n--- Final Reviewed Response ---")
        print(result["final_response"])

        print("\n--- Stored Patient Memory ---")
        print(result["patient_memory"])
