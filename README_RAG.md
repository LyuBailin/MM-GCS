# RAG Development Branch - Gastric Cancer T-Staging

This is a dedicated private branch for developing the **Retrieval-Augmented Generation (RAG)** system for Gastric Cancer T-Staging AI.

## Project Goal
Improve the explainability and accuracy of AI staging by retrieving similar historical cases (images and clinical data) and using LLMs to generate clinical reasoning.

## Development Guidelines
1. **Privacy First**: 
   - DO NOT include any hospital names (e.g., PUMCH / 协和).
   - Use generic terms like "Collaborating Hospital" (合作医院).
   - Ensure all patient data is anonymized.
2. **Focus Areas**:
   - **Case Retrieval**: Efficiently finding similar ultrasound images based on AI-extracted features (SII, BCI, CRI, Fourier).
   - **Clinical Data Integration**: Using tables (Excel/JSON) for cross-modal RAG.
   - **Reasoning Generation**: Prompt engineering for medical LLMs to generate T-stage assessments.
3. **Data Usage**:
   - Use the cleaned datasets provided in the `data/` folder (to be updated).
   - The original raw clinical data and images are excluded from this branch via `.gitignore`.

## Suggested Folder Structure
- `rag/`: Core RAG logic.
- `rag/vector_db/`: Vector database initialization and indexing scripts.
- `rag/prompts/`: System prompts for different LLMs.
- `rag/eval/`: Evaluation scripts for RAG performance.

## Getting Started
1. Install dependencies: `pip install -r api/requirements.txt`
2. Run the API: `python api/explainable_api.py` (Port 8001)
3. Frontend: `cd gastric-scan-next && npm install && npm run dev`

---
*Created for RAG Development Team (Master Students).*
