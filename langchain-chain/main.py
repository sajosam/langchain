import os, re
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnableParallel, RunnableBranch, RunnableLambda
)

load_dotenv()

llm = ChatGroq(model_name="llama-3.3-70b-versatile", temperature=0)
parser = StrOutputParser()

patient_message = "I’ve been tired for two weeks and my HbA1c is 8.2"
memory = {"name": "Alex"}

print("\n🏥 Alex visits the AI Health Assistant\n")

# ------------------------------------------------
# 1) SIMPLE CHAIN → summarize complaint
# ------------------------------------------------
summary_prompt = PromptTemplate.from_template(
    "Summarize this health complaint in 6 words:\n{text}"
)
simple_chain = summary_prompt | llm | parser

summary = simple_chain.invoke({"text": patient_message})
print("[1] Complaint summary:", summary)

# ------------------------------------------------
# 2) SEQUENTIAL CHAIN → extract → risk → action
# ------------------------------------------------
extract_prompt = PromptTemplate.from_template(
    "Extract symptoms or lab findings from:\n{text}\nReturn comma list."
)
risk_prompt = PromptTemplate.from_template(
    "Classify risk (LOW/MODERATE/HIGH) for:\n{findings}"
)
action_prompt = PromptTemplate.from_template(
    "Give next steps for {risk} risk."
)

extract_chain = extract_prompt | llm | parser
risk_chain = risk_prompt | llm | parser
action_chain = action_prompt | llm | parser

sequential = (
    extract_chain
    | RunnableLambda(lambda x: {"findings": x})
    | risk_chain
    | RunnableLambda(lambda r: {"risk": r})
    | action_chain
)

recommendation = sequential.invoke({"text": patient_message})
print("\n[2] Sequential reasoning →", recommendation)

# ------------------------------------------------
# 3) PARALLEL CHAIN → summary + keywords
# ------------------------------------------------
keyword_prompt = PromptTemplate.from_template(
    "Extract 3 keywords from: {text}"
)
keyword_chain = keyword_prompt | llm | parser

parallel = RunnableParallel({
    "summary": simple_chain,
    "keywords": keyword_chain
})

parallel_out = parallel.invoke({"text": patient_message})
print("\n[3] Parallel analysis:", parallel_out)

# ------------------------------------------------
# 4) CONDITIONAL BRANCH → urgent vs normal
# ------------------------------------------------
urgent_chain = PromptTemplate.from_template(
    "Give urgent medical advice."
) | llm | parser

normal_chain = PromptTemplate.from_template(
    "Give general wellness advice."
) | llm | parser

def risk_router(x):
    return "HIGH" if "8.2" in patient_message else "LOW"

branch = RunnableBranch(
    (lambda _: risk_router(_) == "HIGH", urgent_chain),
    (lambda _: risk_router(_) == "LOW", normal_chain),
    normal_chain
)

branch_out = branch.invoke({})
print("\n[4] Conditional response:", branch_out)

# ------------------------------------------------
# 5) TOOL CHAIN → interpret HbA1c
# ------------------------------------------------
def interpret_lab(x):
    match = re.search(r'(\d+\.\d+)', x["text"])
    if not match:
        return "No lab found"
    val = float(match.group(1))
    if val >= 8:
        return "Poor diabetes control (HIGH risk)"
    elif val >= 6.5:
        return "Diabetes (MODERATE risk)"
    return "Normal"

lab_tool = RunnableLambda(interpret_lab)
tool_chain = lab_tool

lab_result = tool_chain.invoke({"text": patient_message})
print("\n[5] Tool output:", lab_result)

# ------------------------------------------------
# 6) MEMORY CHAIN → personalize response
# ------------------------------------------------
mem_prompt = PromptTemplate.from_template(
    "Address the patient {name} and reassure them."
)
mem_chain = mem_prompt | llm | parser
print("\n[6] Memory chain:", mem_chain.invoke(memory))

# ------------------------------------------------
# 7) RAG CHAIN → medical knowledge
# ------------------------------------------------
def mini_retriever(x):
    return {
        "context": "HbA1c measures average blood sugar over 3 months.",
        "question": x["question"]
    }

retriever = RunnableLambda(mini_retriever)

rag_prompt = PromptTemplate.from_template(
    "Use context: {context}\nQ: {question}"
)

rag_chain = retriever | rag_prompt | llm | parser

rag_answer = rag_chain.invoke({"question": "What is HbA1c?"})
print("\n[7] RAG answer:", rag_answer)

print("\n🎯 Final AI understanding:")
print("• Summary:", summary)
print("• Keywords:", parallel_out["keywords"])
print("• Lab insight:", lab_result)
print("• Advice:", branch_out)
