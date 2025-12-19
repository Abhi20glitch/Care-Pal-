# Medical Image Analysis Agent

## Project Overview

This project builds a powerful **ReAct-based AI Agent** capable of analyzing **medical images**, **patient metadata**, and providing **long-term memory support**. The system uses **Google Gemini 2.5 Flash** for multimodal reasoning and **LangChain** to implement tool-using agents. Reports and patient conversations are stored in a **SQLite database** for personalized diagnostics and history-aware responses. The application is deployed using **Streamlit** for an interactive web UI.

---

## Introduction

Medical imaging is one of the most data-intensive and diagnostic-critical areas in healthcare. This system leverages the latest in **multimodal large language models (LLMs)** and **agentic architectures** to:

- Analyze medical images (e.g., chest X-rays, scans).
- Correlate them with patient symptoms and metadata.
- Generate structured, diagnostic reports.
- Store user-specific records for long-term access.
- Provide a conversational assistant to interact with medical history and reports.

---

## Key Features

1. **Multimodal Analysis**: Combines medical image analysis with patient metadata for comprehensive insights.
2. **Long-Term Memory**: Stores user interactions and historical data for personalized experiences.
3. **Interactive UI**: User-friendly interface for seamless interaction and report generation.

---

## How It Works

### 1. Medical Image Analysis

- Users upload images in `PNG`, `JPG`, or `JPEG` formats.
- Gemini 2.5 Flash model processes the image **alongside user symptoms**.
- Extracted insights include:
  - Abnormalities and visible issues.
  - Probable medical conditions.
  - Affected organs.
  - Recommendations and prevention tips.

---

### 2. Medical Report Generation

- The insights from the image are **merged with patient metadata**:
  - Name, Age, Gender
  - Reported symptoms
- A **LangChain LLMChain** is used to generate a **structured medical report**.
- The report includes:
  - Title
  - Key findings
  - Diagnosis summary
  - Prevention/treatment recommendations

---

### 3. User-Specific Long-Term Memory

- Each patient interaction (metadata, image analysis, report, queries) is stored in a **SQLite database**.
- This serves as **persistent memory** for each user.
- Enables:
  - Retrieval of previous diagnoses.
  - Analysis of historical medical trends.
  - Longitudinal health tracking.

---

### 4. Agent Query Interface (ReAct Agent)

- A ReAct-style agent is implemented via `LangChain`'s `initialize_agent`.
- Supports intelligent **tool selection** and **contextual reasoning**.
- Users can ask:
  - “What diseases have I had in the past?”
  - “What were the diagnoses last year?”
- Agent intelligently decides:
  - Whether to search memory.
  - Whether to generate a fresh report.

---

### 5. Streamlit Interface

- Clean and interactive UI built using **Streamlit**.
- Main features:
  - Form-based patient metadata collection.
  - Image uploader with preview.
  - Real-time AI-generated report display.
  - View historical reports and memory logs.
  - Download report and memory data.
  - Agent chat window for querying medical history.

---

## Installation
To run the application, install the required packages:
```
pip install -r requirements.txt
```

---

## How to Run the Application

1. Start the FastAPI server:
```
uvicorn main:app --reload
```
This app will launch at `http://127.0.0.1:8000/docs`.


2. Start the Streamlit interface:
```
streamlit run streamlit/app.py
```
This will launch the Streamlit app at `http://localhost:8501`.

---

## Deployment

To deploy the application, you can use Docker to containerize the application. Here are the steps:

1. Build the Docker image:
```
docker build -t medical-image-analysis-agent .
```

2. Run the Docker container:
```
docker run -p 8000:8000 -p 8501:8501 medical-image-analysis-agent
```

3. Access the Application Open your browser and go to http://127.0.0.1:8000/docs to access the API documentation, and http://127.0.0.1:8501 for the Streamlit UI.

---

## LICENSE
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## Conclusion

This Medical Image Analysis Agent provides a comprehensive solution for analyzing medical images and generating reports. By leveraging advanced AI techniques and a user-friendly interface, it aims to assist healthcare professionals in making informed decisions. 
