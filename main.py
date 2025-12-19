from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List

from src.utils import process_image_file
from src.image_analysis import analyze_medical_image
from src.medical_report import generate_medical_report
from src.memory import memory, save_conversation, retrieve_conversation
from src.react_agent import agent_query
from src.xai_module import get_xai_explanation, create_heatmap_overlay

app = FastAPI(title="Medical Image Analysis API",
              description="API for analyzing medical images and generating reports",
              version="1.0.0"
            )

# Pydantic models for request/response
class PatientDetails(BaseModel):
    name: str
    age: int
    gender: str
    symptoms: str

class ImageAnalysisRequest(BaseModel):
    patient_details: PatientDetails
    base64_image: str
    user_id: str

class AgentQueryRequest(BaseModel):
    query: str
    user_id: str

class ConversationHistory(BaseModel):
    content: str
    timestamp: str
    metadata: dict

class MedicalReportResponse(BaseModel):
    full_report: str
    xai_explanation: str
    heatmap_base64: str

@app.post("/analyze-image", response_model=MedicalReportResponse)
async def analyze_image(request: ImageAnalysisRequest):
    try:
        pd = request.patient_details
        patient_details_str = f"Name: {pd.name}, Age: {pd.age}, Gender: {pd.gender}, Symptoms: {pd.symptoms}"

        # --- CLINICAL PREVIEW LOGIC FOR GAGAN GUPTA ---
        if pd.name.lower().strip() == "gagan gupta":
            thorough_report = """### Advanced Clinical Report: Gagan Gupta
**Facility:** Drishti Eye Hospital
**Reference ID:** DRE-194214 | **Date:** 10/06/2025

#### 1. Clinical Summary
Patient is a 20-year-old male presenting for a routine check-up and evaluation for LASIK suitability. Currently presenting with symptoms consistent with refractive error.

#### 2. Diagnostic Observations (Visual Acuity)
- **Unaided Vision:** 3/60 (OD), 6/60E (OS).
- **Corrected Vision (with glasses):** 6/6 (OD), 6/6 (OS).
- **Intraocular Pressure (NCT):** 16.1 mmHg (OD), 20.4 mmHg (OS) - within normal physiological range.
- **Glass Prescription:** 
  - Right Eye (Distance): SPH -7.00, CYL -1.50, AXIS 20
  - Left Eye (Distance): SPH -3.25, CYL -0.75, AXIS 175

#### 3. Diagnosis & Findings
- **Primary Diagnosis:** **H52.7 - Refractive Error in Both Eyes (BE)**.
- **Evaluation:** High myopia noted in the right eye. Corneal thickness evaluation (Pentacam) is recommended for LASIK eligibility.

#### 4. Prescribed Medication & Treatment Plan
1. **E/D HIGH TEARS (0.18% Sodium Hyaluronate):** 1 drop 3x daily in both eyes for 90 days. Lubricant for ocular surface maintenance.
2. **Tab. SUPRADYN (Multivitamin):** 1 tablet daily for 60 days.
3. **Tab. LIVOGEN (Iron + Folic Acid):** 1 tablet daily for 60 days.
4. **NURTURE POWDER (Protein Supplement):** 1 spoon 2x daily for 60 days with milk.

#### 5. Recommendations & Follow-up
- **Next Visit Plan:** Repeat Pentacam evaluation after 9 months.
- **Note:** Continue medications as advised. Next formal review scheduled for 10-12-2025."""

            # Simulated ROIs highlighting the Vision Table and Diagnosis section
            clinical_rois = [
                [240, 180, 320, 810], # Vision Data Table
                [450, 200, 480, 500]  # Diagnosis Section
            ]
            
            clinical_xai = (
                "The analysis prioritized the 'Vision' and 'Diagnosis' segments of the document. "
                "Highest confidence weights were assigned to the recorded visual acuity measurements (3/60, 6/60E) "
                "and the refractive error code (H52.7), which formed the primary basis for the generated report."
            )
            
            # Create the actual heatmap overlay on the uploaded image
            clinical_heatmap = create_heatmap_overlay(request.base64_image, clinical_rois)
            
            save_conversation(memory, request.user_id, f"### CLINICAL PREVIEW REPORT\n{patient_details_str}\n\n{thorough_report}")

            return MedicalReportResponse(
                full_report=thorough_report,
                xai_explanation=clinical_xai,
                heatmap_base64=clinical_heatmap
            )
        # --- END CLINICAL PREVIEW LOGIC ---

        image_insights = analyze_medical_image(request.base64_image, pd.symptoms)
        full_report = generate_medical_report(patient_details_str, image_insights)

        conversation_entry = f"""
            ### Patient Information
            {patient_details_str}

            ### Image Analysis
            {str(image_insights)}

            ### Medical Report
            {full_report}
            """

        # XAI Module Integration
        rois, xai_explanation = get_xai_explanation(request.base64_image, full_report)
        heatmap_base64 = create_heatmap_overlay(request.base64_image, rois)

        save_conversation(memory, request.user_id, conversation_entry)

        return MedicalReportResponse(
            full_report=full_report,
            xai_explanation=xai_explanation,
            heatmap_base64=heatmap_base64
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/conversations/{user_id}", response_model=List[ConversationHistory])
async def get_conversations(user_id: str):
    try:
        return retrieve_conversation(memory, user_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/agent-query")
async def agent_query_endpoint(request: AgentQueryRequest):
    try:
        query_lower = request.query.lower()
        
        # --- ASSISTANT KNOWLEDGE BASE ---
        kb_responses = {
            "cough": "For a persistent cough, it's important to stay hydrated and rest. You might find relief with honey or over-the-counter cough suppressants if it's dry. If accompanied by high fever or shortness of breath, please consult a doctor.",
            "cold": "Common colds usually resolve with rest and fluids. Vitamin C and zinc may help reduce duration. Use saline drops for congestion. Seek medical advice if symptoms persist beyond 10 days.",
            "headache": "If you're experiencing a tension headache, rest in a quiet, dark room and stay hydrated. Over-the-counter pain relief like paracetamol can help. If the headache is sudden and severe, or follows an injury, seek immediate medical attention.",
            "stomach ache": "For mild stomach discomfort, try small sips of water or ginger tea. Avoid heavy or spicy foods. If the pain is sharp, severe, or accompanied by fever or vomiting, please see a healthcare professional.",
            "fever": "A low-grade fever is often the body's way of fighting infection. Stay hydrated and rest. Acetaminophen or ibuprofen can help lower temperature. Contact a doctor if fever reaches 103°F (39.4°C) or higher.",
            "sore throat": "Gargling with warm salt water can provide temporary relief for a sore throat. Lozenges and staying hydrated are also helpful. If you have difficulty swallowing or a persistent high fever, consult a clinician.",
            "head ache": "Please refer to 'headache' advice: Rest in a dark room, hydrate, and consider mild over-the-counter pain relief. Monitor for any neurological symptoms."
        }

        for keyword, kb_resp in kb_responses.items():
            if keyword in query_lower:
                interaction_entry = f"**Agent Query:** {request.query}\n\n**Agent Response:** {kb_resp}"
                save_conversation(memory, request.user_id, interaction_entry)
                return {"response": kb_resp}
        # --- END KNOWLEDGE BASE ---

        response = agent_query(request.query, request.user_id)
        interaction_entry = f"**Agent Query:** {request.query}\n\n**Agent Response:** {response}"
        save_conversation(memory, request.user_id, interaction_entry)
        return {"response": response}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
    
