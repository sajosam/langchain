import os, re
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnableParallel, RunnableBranch, RunnableLambda
)
from datetime import datetime
from typing import Dict, List

load_dotenv()
llm = ChatGroq(model_name="llama-3.3-70b-versatile", temperature=0)
parser = StrOutputParser()

# =============================================================================
# VISUAL CHAIN FLOW TRACKER
# =============================================================================
class ChainFlowTracker:
    """Tracks and visualizes the chain execution flow"""
    
    def __init__(self):
        self.steps = []
        self.current_step = 0
        
    def start_chain(self, chain_type: str, description: str, audience: str):
        """Mark the start of a chain execution"""
        self.current_step += 1
        step = {
            'step': self.current_step,
            'chain_type': chain_type,
            'description': description,
            'audience': audience,
            'start_time': datetime.now(),
            'status': 'running'
        }
        self.steps.append(step)
        
        # Visual representation
        print(f"\n{'='*80}")
        print(f"🔗 CHAIN #{self.current_step}: {chain_type.upper()}")
        print(f"{'='*80}")
        print(f"📝 Purpose: {description}")
        print(f"👥 Used By: {audience}")
        print(f"⏰ Started: {step['start_time'].strftime('%H:%M:%S')}")
        print(f"{'─'*80}")
        
    def log_input(self, data: str):
        """Log chain input"""
        print(f"\n📥 INPUT:")
        print(f"   {data[:200]}{'...' if len(data) > 200 else ''}")
        
    def log_processing(self, message: str):
        """Log processing steps"""
        print(f"⚙️  PROCESSING: {message}")
        
    def log_output(self, data: str, show_full: bool = False):
        """Log chain output"""
        print(f"\n📤 OUTPUT:")
        if show_full or len(data) <= 300:
            print(f"   {data}")
        else:
            print(f"   {data[:300]}...")
            print(f"   [Truncated - Full output {len(data)} characters]")
            
    def complete_chain(self, success: bool = True):
        """Mark chain as complete"""
        if self.steps:
            self.steps[-1]['status'] = 'success' if success else 'failed'
            self.steps[-1]['end_time'] = datetime.now()
            duration = (self.steps[-1]['end_time'] - self.steps[-1]['start_time']).total_seconds()
            
            status_icon = "✅" if success else "❌"
            print(f"\n{status_icon} COMPLETED in {duration:.2f}s")
            print(f"{'='*80}\n")
            
    def show_flow_summary(self):
        """Show complete flow summary"""
        print("\n" + "="*80)
        print("📊 CHAIN EXECUTION FLOW SUMMARY")
        print("="*80)
        
        for step in self.steps:
            duration = (step['end_time'] - step['start_time']).total_seconds()
            status_icon = "✅" if step['status'] == 'success' else "❌"
            
            print(f"\n{status_icon} Step {step['step']}: {step['chain_type']}")
            print(f"   ├─ Purpose: {step['description']}")
            print(f"   ├─ Audience: {step['audience']}")
            print(f"   └─ Duration: {duration:.2f}s")
        
        total_time = sum((s['end_time'] - s['start_time']).total_seconds() for s in self.steps)
        print(f"\n⏱️  Total Processing Time: {total_time:.2f}s")
        print("="*80 + "\n")

# Global tracker
tracker = ChainFlowTracker()

# =============================================================================
# PATIENT DATABASE
# =============================================================================
PATIENT_DATABASE = {
    "P001": {
        "name": "Alex Johnson",
        "age": 42,
        "gender": "Male",
        "conditions": ["Type 2 Diabetes", "Hypertension"],
        "medications": ["Metformin 1000mg", "Lisinopril 10mg"],
        "allergies": ["Penicillin"],
        "last_visit": "2024-12-15"
    },
    "P002": {
        "name": "Maria Garcia",
        "age": 67,
        "gender": "Female",
        "conditions": ["Asthma", "Osteoarthritis"],
        "medications": ["Albuterol inhaler", "Ibuprofen 400mg"],
        "allergies": ["Sulfa drugs"],
        "last_visit": "2025-01-10"
    }
}

# =============================================================================
# CHAIN 1: SIMPLE CHAIN - Complaint Normalization
# =============================================================================
def simple_chain_normalize(text: str, verbose: bool = True) -> str:
    """
    CHAIN TYPE: Simple Chain
    PURPOSE: One-step transformation
    AUDIENCE: Nurses, Medical Assistants, Front Desk
    WHEN TO USE: Need quick, single-step processing
    """
    if verbose:
        tracker.start_chain(
            chain_type="SIMPLE CHAIN",
            description="Normalize patient complaint into medical terminology",
            audience="Nurses, Medical Assistants, Front Desk Staff"
        )
        tracker.log_input(f"Patient complaint: '{text}'")
    
    prompt = PromptTemplate.from_template(
        "Normalize this into professional medical language (1 sentence):\n{text}"
    )
    chain = prompt | llm | parser
    
    if verbose:
        tracker.log_processing("Converting casual language to medical terminology...")
    
    result = chain.invoke({"text": text})
    
    if verbose:
        tracker.log_output(result)
        tracker.complete_chain()
    
    return result

# =============================================================================
# CHAIN 2: SEQUENTIAL CHAIN - Step-by-Step Reasoning
# =============================================================================
def sequential_chain_analyze(text: str, verbose: bool = True) -> Dict:
    """
    CHAIN TYPE: Sequential Chain
    PURPOSE: Multi-step reasoning pipeline
    AUDIENCE: Physicians, Nurse Practitioners
    WHEN TO USE: Need structured diagnostic reasoning
    """
    if verbose:
        tracker.start_chain(
            chain_type="SEQUENTIAL CHAIN",
            description="3-step clinical reasoning: Extract → Assess → Recommend",
            audience="Physicians, Nurse Practitioners, Physician Assistants"
        )
        tracker.log_input(text)
    
    # Step 1: Extract
    if verbose:
        tracker.log_processing("STEP 1/3: Extracting clinical findings...")
    
    extract_prompt = PromptTemplate.from_template(
        "Extract symptoms, vitals, labs from: {text}\nList concisely:"
    )
    findings = (extract_prompt | llm | parser).invoke({"text": text})
    
    if verbose:
        print(f"   ✓ Findings: {findings[:100]}...")
    
    # Step 2: Risk Assessment
    if verbose:
        tracker.log_processing("STEP 2/3: Assessing risk level...")
    
    risk_prompt = PromptTemplate.from_template(
        "Classify risk as LOW/MODERATE/HIGH/CRITICAL for:\n{signals}\nBrief reason:"
    )
    risk = (risk_prompt | llm | parser).invoke({"signals": findings})
    
    if verbose:
        print(f"   ✓ Risk: {risk[:80]}...")
    
    # Step 3: Actions
    if verbose:
        tracker.log_processing("STEP 3/3: Generating action plan...")
    
    action_prompt = PromptTemplate.from_template(
        "For {risk} risk, recommend: timeframe, tests, provider type (brief):"
    )
    actions = (action_prompt | llm | parser).invoke({"risk": risk})
    
    result = {
        "findings": findings,
        "risk": risk,
        "actions": actions
    }
    
    if verbose:
        tracker.log_output(f"Findings: {findings}\n\nRisk: {risk}\n\nActions: {actions}")
        tracker.complete_chain()
    
    return result

# =============================================================================
# CHAIN 3: TOOL CHAIN - Domain Logic Application
# =============================================================================
def tool_chain_lab_interpreter(text: str, verbose: bool = True) -> str:
    """
    CHAIN TYPE: Tool Chain (Function-based)
    PURPOSE: Apply domain-specific business logic
    AUDIENCE: Lab Technicians, Clinical Specialists
    WHEN TO USE: Need to apply rules/guidelines programmatically
    """
    if verbose:
        tracker.start_chain(
            chain_type="TOOL CHAIN",
            description="Apply ADA clinical guidelines to HbA1c values",
            audience="Lab Technicians, Endocrinologists, Clinical Staff"
        )
        tracker.log_input(text)
    
    def interpret_hba1c(x):
        """Apply American Diabetes Association guidelines"""
        m = re.search(r'HbA1c.*?(\d+\.\d+)', x["text"], re.IGNORECASE)
        
        if not m:
            return "No HbA1c value detected"
        
        val = float(m.group(1))
        
        if verbose:
            tracker.log_processing(f"Extracted HbA1c value: {val}%")
            tracker.log_processing("Applying ADA guidelines...")
        
        if val >= 9.0:
            return f"CRITICAL: HbA1c {val}% - Severe, immediate endocrine consult"
        elif val >= 8.0:
            return f"HIGH RISK: HbA1c {val}% - Poor control, adjust medications"
        elif val >= 6.5:
            return f"MODERATE: HbA1c {val}% - Diabetes range, optimize treatment"
        elif val >= 5.7:
            return f"LOW-MODERATE: HbA1c {val}% - Prediabetes, lifestyle changes"
        else:
            return f"NORMAL: HbA1c {val}% - Good control"
    
    tool = RunnableLambda(interpret_hba1c)
    result = tool.invoke({"text": text})
    
    if verbose:
        tracker.log_output(result)
        tracker.complete_chain()
    
    return result

# =============================================================================
# CHAIN 4: CONDITIONAL BRANCH - Decision Routing
# =============================================================================
def conditional_chain_triage(risk_level: str, verbose: bool = True) -> str:
    """
    CHAIN TYPE: Conditional Branch
    PURPOSE: Route to different protocols based on conditions
    AUDIENCE: ER Staff, Paramedics, Triage Nurses
    WHEN TO USE: Different workflows for different scenarios
    """
    if verbose:
        tracker.start_chain(
            chain_type="CONDITIONAL BRANCH",
            description="Route to appropriate protocol based on risk level",
            audience="ER Staff, Paramedics, Urgent Care Triage Nurses"
        )
        tracker.log_input(f"Risk Level: {risk_level}")
        tracker.log_processing("Evaluating routing conditions...")
    
    critical = PromptTemplate.from_template(
        "CRITICAL protocol: Immediate actions (3 bullets):"
    ) | llm | parser
    
    high = PromptTemplate.from_template(
        "HIGH PRIORITY protocol: Urgent actions within 30min (3 bullets):"
    ) | llm | parser
    
    moderate = PromptTemplate.from_template(
        "STANDARD protocol: Routine actions within 2-4 hours (3 bullets):"
    ) | llm | parser
    
    low = PromptTemplate.from_template(
        "WELLNESS protocol: Preventive care (3 bullets):"
    ) | llm | parser
    
    branch = RunnableBranch(
        (lambda x: "CRITICAL" in x["risk"].upper(), critical),
        (lambda x: "HIGH" in x["risk"].upper(), high),
        (lambda x: "MODERATE" in x["risk"].upper(), moderate),
        low
    )
    
    if verbose:
        if "CRITICAL" in risk_level.upper():
            tracker.log_processing("✓ Condition matched: CRITICAL → Emergency protocol")
        elif "HIGH" in risk_level.upper():
            tracker.log_processing("✓ Condition matched: HIGH → Urgent protocol")
        elif "MODERATE" in risk_level.upper():
            tracker.log_processing("✓ Condition matched: MODERATE → Standard protocol")
        else:
            tracker.log_processing("✓ Condition matched: LOW → Wellness protocol")
    
    result = branch.invoke({"risk": risk_level})
    
    if verbose:
        tracker.log_output(result)
        tracker.complete_chain()
    
    return result

# =============================================================================
# CHAIN 5: PARALLEL CHAIN - Simultaneous Processing
# =============================================================================
def parallel_chain_documentation(text: str, verbose: bool = True) -> Dict:
    """
    CHAIN TYPE: Parallel Chain
    PURPOSE: Generate multiple outputs simultaneously
    AUDIENCE: Medical Records, Billing, Quality Assurance
    WHEN TO USE: Need multiple independent outputs at once
    """
    if verbose:
        tracker.start_chain(
            chain_type="PARALLEL CHAIN",
            description="Generate 3 documents simultaneously: Clinical Note + ICD-10 + Patient Instructions",
            audience="Medical Records, Billing Dept, Quality Assurance"
        )
        tracker.log_input(text)
        tracker.log_processing("Running 3 chains in parallel...")
        print("   ├─ Chain A: Clinical summary")
        print("   ├─ Chain B: ICD-10 codes")
        print("   └─ Chain C: Patient instructions")
    
    clinical = PromptTemplate.from_template(
        "Clinical summary (2 sentences): {text}"
    ) | llm | parser
    
    icd10 = PromptTemplate.from_template(
        "Top 3 ICD-10 codes for: {text}"
    ) | llm | parser
    
    instructions = PromptTemplate.from_template(
        "Patient discharge instructions (3 bullets): {text}"
    ) | llm | parser
    
    parallel = RunnableParallel({
        "clinical_note": clinical,
        "icd10_codes": icd10,
        "patient_instructions": instructions
    })
    
    result = parallel.invoke({"text": text})
    
    if verbose:
        output = f"Clinical Note:\n{result['clinical_note']}\n\n"
        output += f"ICD-10 Codes:\n{result['icd10_codes']}\n\n"
        output += f"Patient Instructions:\n{result['patient_instructions']}"
        tracker.log_output(output)
        tracker.complete_chain()
    
    return result

# =============================================================================
# CHAIN 6: MEMORY CHAIN - Personalization with Context
# =============================================================================
def memory_chain_personalized_care(patient_id: str, verbose: bool = True) -> str:
    """
    CHAIN TYPE: Memory Chain
    PURPOSE: Use persistent context for personalization
    AUDIENCE: Primary Care Physicians, Care Managers
    WHEN TO USE: Need continuity of care with patient history
    """
    patient = PATIENT_DATABASE.get(patient_id, {})
    
    if verbose:
        tracker.start_chain(
            chain_type="MEMORY CHAIN",
            description="Personalized response using patient medical history",
            audience="Primary Care Physicians, Care Managers, Chronic Disease Teams"
        )
        tracker.log_input(f"Patient ID: {patient_id}")
        tracker.log_processing(f"Loading patient context: {patient.get('name', 'Unknown')}")
        tracker.log_processing(f"Known conditions: {', '.join(patient.get('conditions', []))}")
        tracker.log_processing(f"Active medications: {', '.join(patient.get('medications', []))}")
    
    prompt = PromptTemplate.from_template(
        """You are {name}'s primary care physician.
        
Patient: {name}, {age}yo {gender}
Conditions: {conditions}
Medications: {medications}
Allergies: {allergies}
Last visit: {last_visit}

Write a brief, personalized greeting (2-3 sentences):"""
    )
    
    chain = prompt | llm | parser
    result = chain.invoke(patient)
    
    if verbose:
        tracker.log_output(result)
        tracker.complete_chain()
    
    return result

# =============================================================================
# CHAIN 7: RAG CHAIN - Knowledge Retrieval
# =============================================================================
def rag_chain_clinical_guidelines(question: str, verbose: bool = True) -> str:
    """
    CHAIN TYPE: RAG (Retrieval Augmented Generation)
    PURPOSE: Retrieve and apply medical knowledge
    AUDIENCE: Medical Residents, Specialists, Researchers
    WHEN TO USE: Need evidence-based answers from knowledge base
    """
    if verbose:
        tracker.start_chain(
            chain_type="RAG CHAIN",
            description="Retrieve clinical guidelines and generate evidence-based response",
            audience="Medical Residents, Specialists, Clinical Researchers"
        )
        tracker.log_input(f"Question: {question}")
    
    def retriever(x):
        """Simulated knowledge base retrieval"""
        q = x["question"].lower()
        
        if verbose:
            tracker.log_processing("Searching knowledge base...")
        
        context = ""
        if "hba1c" in q or "diabetes" in q:
            context = "HbA1c measures 2-3 month average glucose. Targets: <7% adults, <8% elderly. Check every 3-6 months."
            if verbose:
                tracker.log_processing("✓ Found: Diabetes management guidelines")
        
        if "chest pain" in q:
            context += " Chest pain red flags: crushing, radiating, SOB, sweating. Protocol: immediate ECG, troponin."
            if verbose:
                tracker.log_processing("✓ Found: Cardiac protocol")
        
        if not context:
            context = "No specific guidelines found in knowledge base."
            if verbose:
                tracker.log_processing("⚠ No matching guidelines found")
        
        return {"context": context, "question": x["question"]}
    
    prompt = PromptTemplate.from_template(
        """Based on clinical guidelines:
{context}

Question: {question}

Evidence-based answer:"""
    )
    
    chain = RunnableLambda(retriever) | prompt | llm | parser
    result = chain.invoke({"question": question})
    
    if verbose:
        tracker.log_output(result)
        tracker.complete_chain()
    
    return result

# =============================================================================
# USER-FRIENDLY INTERFACE
# =============================================================================
def interactive_menu():
    """Interactive menu for chain demonstrations"""
    print("\n" + "="*80)
    print("🏥 HEALTHCARE AI CHAIN DEMONSTRATION SYSTEM")
    print("="*80)
    print("\nChoose a chain type to demonstrate:\n")
    print("1. SIMPLE CHAIN - Quick complaint normalization")
    print("2. SEQUENTIAL CHAIN - Step-by-step diagnostic reasoning")
    print("3. TOOL CHAIN - Lab value interpretation with guidelines")
    print("4. CONDITIONAL BRANCH - Risk-based triage routing")
    print("5. PARALLEL CHAIN - Multi-document generation")
    print("6. MEMORY CHAIN - Personalized care with patient history")
    print("7. RAG CHAIN - Evidence-based clinical guidance")
    print("8. FULL PIPELINE - Complete workflow demonstration")
    print("9. EXIT")
    
    return input("\nSelect option (1-9): ").strip()

def run_demo():
    """Run interactive demonstration"""
    
    sample_complaint = "I've been really tired for 2 weeks, always thirsty, and my HbA1c test showed 8.2%"
    
    while True:
        choice = interactive_menu()
        
        if choice == "1":
            print("\n" + "🔹 DEMONSTRATING: SIMPLE CHAIN" + "\n")
            simple_chain_normalize(sample_complaint, verbose=True)
            
        elif choice == "2":
            print("\n" + "🔹 DEMONSTRATING: SEQUENTIAL CHAIN" + "\n")
            sequential_chain_analyze(sample_complaint, verbose=True)
            
        elif choice == "3":
            print("\n" + "🔹 DEMONSTRATING: TOOL CHAIN" + "\n")
            tool_chain_lab_interpreter(sample_complaint, verbose=True)
            
        elif choice == "4":
            print("\n" + "🔹 DEMONSTRATING: CONDITIONAL BRANCH" + "\n")
            conditional_chain_triage("HIGH RISK: HbA1c 8.2% indicates poor diabetes control", verbose=True)
            
        elif choice == "5":
            print("\n" + "🔹 DEMONSTRATING: PARALLEL CHAIN" + "\n")
            parallel_chain_documentation(sample_complaint, verbose=True)
            
        elif choice == "6":
            print("\n" + "🔹 DEMONSTRATING: MEMORY CHAIN" + "\n")
            memory_chain_personalized_care("P001", verbose=True)
            
        elif choice == "7":
            print("\n" + "🔹 DEMONSTRATING: RAG CHAIN" + "\n")
            rag_chain_clinical_guidelines("What are the HbA1c management guidelines?", verbose=True)
            
        elif choice == "8":
            print("\n" + "🔹 DEMONSTRATING: FULL PIPELINE" + "\n")
            run_full_pipeline("P001", sample_complaint)
            
        elif choice == "9":
            print("\n👋 Thank you for using the Healthcare AI Chain Demo!")
            break
            
        else:
            print("\n❌ Invalid choice. Please select 1-9.")
        
        input("\nPress Enter to continue...")

def run_full_pipeline(patient_id: str, complaint: str):
    """Execute complete pipeline with all chains"""
    
    print("\n" + "="*80)
    print("🏥 COMPLETE HEALTHCARE WORKFLOW")
    print("="*80)
    print(f"Patient: {PATIENT_DATABASE[patient_id]['name']}")
    print(f"Complaint: {complaint}")
    
    # Reset tracker
    global tracker
    tracker = ChainFlowTracker()
    
    # Execute all chains
    normalized = simple_chain_normalize(complaint, verbose=True)
    analysis = sequential_chain_analyze(complaint, verbose=True)
    lab_result = tool_chain_lab_interpreter(complaint, verbose=True)
    protocol = conditional_chain_triage(analysis['risk'], verbose=True)
    docs = parallel_chain_documentation(complaint, verbose=True)
    personalized = memory_chain_personalized_care(patient_id, verbose=True)
    guidelines = rag_chain_clinical_guidelines("What are HbA1c management guidelines?", verbose=True)
    
    # Show flow summary
    tracker.show_flow_summary()
    
    # Final summary
    print("\n" + "="*80)
    print("📋 FINAL CARE PLAN SUMMARY")
    print("="*80)
    print(f"\n✅ Normalized Complaint: {normalized[:150]}...")
    print(f"\n✅ Risk Level: {analysis['risk'][:100]}...")
    print(f"\n✅ Lab Interpretation: {lab_result}")
    print(f"\n✅ Assigned Protocol: {protocol[:200]}...")
    print(f"\n✅ Documentation Generated: Clinical Note, ICD-10 Codes, Patient Instructions")
    print(f"\n✅ Personalized Greeting: {personalized[:150]}...")
    print("="*80 + "\n")

# =============================================================================
# MAIN EXECUTION
# =============================================================================
if __name__ == "__main__":
    # Run interactive demo
    run_demo()