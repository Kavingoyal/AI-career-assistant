# AI Career & Interview Agent

An incremental, modular AI career and placement mentor built with Python, designed to evolve from a focused chat assistant (V1) into a stateful, agentic personal placement system (V8).

> **Current Status:** **V1 Complete** — Basic AI Career Assistant with modular LLM abstraction, session-scoped conversation memory, centralized logging, environment validation, and automated unit tests.

---

## V1 Features

- **Career Mentor Chat UI (Streamlit):** Clean interactive chat interface for career, internship, DSA, ML, and placement preparation questions.
- **Multi-Turn Session Memory:** Maintains conversation context inside the current browser session with a configurable sliding-window limit (`MAX_HISTORY_MESSAGES`).
- **Modular LLM Abstraction:** Provider-agnostic `LLMClient` interface (`src/llm/base.py`) decoupled from the Google Gemini adapter (`src/llm/gemini_client.py` using the official `google-genai` SDK).
- **Grounded System Prompt:** Separate prompt module (`src/prompts/career_prompt.py`) encouraging structured advice, honesty about uncertainty, and clear V1 boundaries.
- **Fail-Fast Configuration & Secret Safety:** Validates `.env` settings into an immutable `Settings` dataclass while hiding `gemini_api_key` from `repr`/logs.
- **Centralized Logging & Error Handling:** Structured console logger (`src/utils/logger.py`) with duplicate-handler protection for Streamlit reruns, plus friendly error banners for config, validation, rate-limit, auth, and `5xx` errors.
- **Offline Unit Tests:** 13 `pytest` tests verifying assistant logic and config validation with zero API calls.

### Known V1 Limitations

- Conversation history lives only in Streamlit `st.session_state` and resets on browser refresh (no database persistence yet).
- Responses are non-streaming (the reply appears once generation completes).
- No resume PDF parsing, RAG document upload, DSA tracking, mock interviews, or multi-agent orchestration yet—those arrive in V2–V8.

---

## V1 Architecture

```mermaid
flowchart LR
    UI["Streamlit UI\n(app.py)"] --> SVC["CareerAssistantService\n(src/services/assistant.py)"]
    SVC --> PRM["System Prompt\n(src/prompts/career_prompt.py)"]
    SVC --> IFACE["LLMClient Interface\n(src/llm/base.py)"]
    IFACE --> GEM["GeminiClient\n(src/llm/gemini_client.py)"]
    CFG["Settings Loader\n(src/config.py)"] --> UI
    LOG["Logger\n(src/utils/logger.py)"] --> SVC
    LOG --> GEM
```

**Why this structure?**
- `app.py` handles UI and `st.session_state` only.
- `CareerAssistantService` is stateless and provider-agnostic (easy to unit test with `FakeLLMClient` and reuse later inside FastAPI or LangGraph).
- `GeminiClient` isolates all `google-genai` SDK calls, role translation (`"assistant"` → `"model"`), and error mapping into `LLMError`.

---

## Project Structure

```text
AI-career-interview-agent/
├── app.py                        # Streamlit UI & session state
├── src/
│   ├── __init__.py
│   ├── config.py                 # Env loading & immutable Settings validation
│   ├── llm/
│   │   ├── __init__.py
│   │   ├── base.py               # ChatMessage, LLMError, LLMClient contract
│   │   └── gemini_client.py      # Google Gemini SDK adapter
│   ├── prompts/
│   │   ├── __init__.py
│   │   └── career_prompt.py      # Career mentor system prompt
│   ├── services/
│   │   ├── __init__.py
│   │   └── assistant.py          # Validation, sliding-window trimming, LLM call
│   └── utils/
│       ├── __init__.py
│       └── logger.py             # Centralized console logger
├── tests/
│   ├── __init__.py
│   ├── test_assistant.py         # Unit tests with FakeLLMClient
│   └── test_config.py            # Unit tests with isolated monkeypatched env
├── .env.example                  # Safe environment variable template
├── .gitignore                    # Excludes .env, .venv/, caches, logs
├── requirements.txt              # Pinned V1 dependencies
└── README.md
```

---

## Setup & Usage (Windows PowerShell)

### Prerequisites
- Python **3.12** (tested with 3.12.6)
- Git
- A Google Gemini API key from [Google AI Studio](https://aistudio.google.com/)

### 1. Create and Activate Virtual Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install Dependencies
```powershell
python -m pip install -r requirements.txt
```

### 3. Configure Environment Variables
```powershell
Copy-Item .env.example .env
```
Open `.env` and replace `your_gemini_api_key_here` with your real Gemini API key:
```text
GEMINI_API_KEY=your_real_key_here
GEMINI_MODEL=gemini-3.8-flash
MAX_HISTORY_MESSAGES=20
LOG_LEVEL=INFO
```
> **Security:** Never commit `.env` or share your API key. `.gitignore` excludes `.env` and `.venv/` by default, while `.env.example` stays tracked as a safe template.

### 4. Run the Application
```powershell
streamlit run app.py
```
Press `Ctrl + C` in the terminal to stop the server.

### 5. Run Unit Tests
```powershell
pytest -v
```
All tests run offline using `FakeLLMClient` and isolated environment variables (no API calls or real `.env` access).

---

## Development Roadmap

- [x] **V1:** Basic AI Career Assistant (Streamlit, modular Gemini client, session memory, logging, tests)
- [ ] **V2:** Resume & Job Description Analyzer
- [ ] **V3:** Personal Knowledge Base with RAG (ChromaDB)
- [ ] **V4:** DSA Tracking & Recommendation Agent
- [ ] **V5:** AI Mock Interview Agent
- [ ] **V6:** Autonomous Preparation Planner (LangGraph + human-in-the-loop)
- [ ] **V7:** ML-Based Personalization & Performance Prediction
- [ ] **V8:** Production Backend/Frontend (FastAPI, PostgreSQL, React/Tailwind), Deployment & Full Docs
