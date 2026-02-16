import re
from datetime import datetime
from typing import Dict, List

from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnableLambda,
    RunnableParallel,
    RunnableBranch
)

# =====================================================
# SETUP
# =====================================================

load_dotenv()

llm = ChatGroq(
    model_name="llama-3.3-70b-versatile",
    temperature=0
)

parser = StrOutputParser()

# =====================================================
# MEMORY COMPONENT
# =====================================================

patient_memory: Dict[str, Dict] = {}

def get_memory(user_id: str):
    return patient_memory.setdefault(user_id, {
        "symptoms": [],
        "labs": {},
        "risk_history": []
    })

# =====================================================
# TOOL — MEDICAL RISK ENGINE (RunnableLambda)
# =====================================================

def risk_tool(data):
    labs = data.get("labs", "")
    match = re.search(r"(\d+\.?\d*)", labs)

    if not match:
        risk = "UNKNOWN"
    else:
        hba1c = float(match.group(1))

        if hba1c >= 8:
            risk = "HIGH"
        elif hba1c >= 6.5:
            risk = "MODERATE"
        else:
            risk = "LOW"

    data["risk"] = risk
    return data

risk_runnable = RunnableLambda(risk_tool)

# =====================================================
# STEP 1 — CLEAN INPUT (RunnableLambda)
# =====================================================

clean_input = RunnableLambda(
    lambda x: {
        "user_id": x["user_id"],
        "text": x["text"].strip()
    }
)

# =====================================================
# STEP 2 — PARALLEL EXTRACTION (RunnableParallel)
# =====================================================

symptom_prompt = PromptTemplate.from_template(
    "Extract symptoms from: {text}"
)

lab_prompt = PromptTemplate.from_template(
    "Extract lab values from: {text}"
)

symptom_chain = symptom_prompt | llm | parser
lab_chain = lab_prompt | llm | parser

parallel_extract = RunnableParallel({
    "symptoms": symptom_chain,
    "labs": lab_chain,
    "text": RunnableLambda(lambda x: x["text"]),
    "user_id": RunnableLambda(lambda x: x["user_id"])
})

# =====================================================
# STEP 3 — MEMORY INJECTION (RunnableLambda)
# =====================================================

def memory_step(data):
    mem = get_memory(data["user_id"])

    mem["symptoms"].append(data["symptoms"])
    mem["labs"]["latest"] = data["labs"]

    data["memory"] = mem
    return data

memory_runnable = RunnableLambda(memory_step)

# =====================================================
# STEP 4 — RESPONSE GENERATORS
# =====================================================

low_prompt = PromptTemplate.from_template(
    """
Patient symptoms: {symptoms}
Risk level: LOW

Provide general safe advice.
"""
)

high_prompt = PromptTemplate.from_template(
    """
Patient symptoms: {symptoms}
Risk level: HIGH

Provide urgent but non-diagnostic advice.
"""
)

low_chain = low_prompt | llm | parser
high_chain = high_prompt | llm | parser

# =====================================================
# STEP 5 — CONDITIONAL ROUTING (RunnableBranch)
# =====================================================

branch = RunnableBranch(
    (lambda x: x["risk"] == "HIGH",
     RunnableLambda(lambda x: {"symptoms": x["symptoms"]})
     | high_chain),

    RunnableLambda(lambda x: {"symptoms": x["symptoms"]})
    | low_chain
)

# =====================================================
# STEP 6 — SUPERVISOR REVIEW
# =====================================================

supervisor_prompt = PromptTemplate.from_template(
    """
You are a clinical supervisor.

Ensure response is safe and non-diagnostic.

Response:
{response}

Rewrite safely if needed.
"""
)

supervisor_chain = supervisor_prompt | llm | parser

supervisor_runnable = RunnableLambda(
    lambda x: {"response": x}
) | supervisor_chain

# =====================================================
# FULL PIPELINE COMPOSITION
# =====================================================

pipeline = (
    clean_input
    | parallel_extract
    | memory_runnable
    | risk_runnable
    | branch
    | supervisor_runnable
)

# =====================================================
# RUN DEMO
# =====================================================

if __name__ == "__main__":

    print("\n🏥 Clinical Intake Risk Assessment Pipeline\n")

    user_id = input("Enter patient ID: ")

    while True:

        text = input("\nPatient message (or exit): ")

        if text.lower() == "exit":
            break

        result = pipeline.invoke({
            "user_id": user_id,
            "text": text
        })

        print("\n--- Final Supervisor Approved Response ---\n")
        print(result)
