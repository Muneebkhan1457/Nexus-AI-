# 🚀 Nexus AI: Simplified Multi-Agent Research System

Welcome to **Nexus AI**! This project is a professional, high-performance research platform that uses multiple "Agents" to find and summarize information from the web and your own documents.

---

## 📂 Simplified Folder Structure
I have simplified the project to only the files you actually need to run it. Here is what each folder does:

### 1. `nexusai/` (The Core Engine)
This is where all the logic lives.
- **`agents/`**: Contains the "Brains" of the system. Each file is a different agent (Planner, Critic, etc.).
- **`core/`**: The backbone of the project.
  - `config.py`: Handles your API keys and project settings.
  - `llm.py`: Connects to **Mistral AI**. (OpenAI code has been removed for simplicity).
  - `graph.py`: Orchestrates how the agents talk to each other.
  - `models.py`: Defines what the data looks like (Claims, Reports, etc.).
  - `scoring.py`: Calculates how "confident" we are in the answer.
- **`retrieval/`**: The "Hands" of the system.
  - `web.py`: Searches the internet using **Tavily**.
  - `documents.py`: Searches your uploaded PDFs and text files.
  - `uploads.py`: Handles saving the files you upload in the UI.

### 2. `frontend/` (The User Interface)
- **`streamlit_app.py`**: The main file that creates the beautiful website you see. It handles the chat box, the upload button, and displays the final report.

### 3. `data/documents/`
- This is where your uploaded files are stored so the AI can read them later.

---

## 🤖 Meet the Agents (How it Works)
In an interview, you can explain that the project uses a **Multi-Agent Architecture**. Instead of one AI doing everything, we have specialized roles:

1. **Query Planner Agent**: 🎯 
   - Takes your question and breaks it into 3-5 smaller search queries.
   - *Example:* If you ask "Tell me about Karachi," it creates queries for "Karachi history," "Karachi economy," etc.

2. **Retrieval Agents**: 🌐 
   - These agents go out to the web (Tavily) and look through your documents to find raw text.

3. **Evidence Extraction Agent**: 🧠 
   - Reads the raw text and extracts only the important **Facts** (Claims). It ignores the "noise" and "ads."

4. **Critic Agent**: ⚖️ 
   - Reviews the facts. If they are weak or don't answer the question, it asks the Planner to try again. This prevents "hallucinations."

5. **Report Generator Agent**: ✍️ 
   - Takes all the verified facts and writes the final, professional report with an Executive Summary and Analysis.

---

## 🛠️ How to Run Locally

### 1. Setup Environment
Create a `.env` file in the root folder and add your keys:
```env
MISTRAL_API_KEY=your_mistral_key_here
TAVILY_API_KEY=your_tavily_key_here
```

### 2. Run the Backend
Open a terminal and run:
```powershell
python -m uvicorn nexusai.api.main:app --reload --host 127.0.0.1 --port 8001
```

### 3. Run the Frontend
Open a second terminal and run:
```powershell
streamlit run frontend/streamlit_app.py --server.port 8502
```

---

## 🌟 Why this project is special?
- **Vectorless RAG**: It searches documents efficiently without needing a heavy database.
- **Ultra-Stable**: It has built-in "Safe Mode" to handle API rate limits without crashing.
- **High Fidelity**: It provides professional, cited reports instead of simple chat answers.
