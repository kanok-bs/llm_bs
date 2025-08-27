# Step-by-Step Guide to Run the Project

This guide will help you set up and run the FastAPI project in this repository.

## 1. Prerequisites

- Python 3.12 installed on your system
- (Recommended) [virtualenv](https://virtualenv.pypa.io/) or [venv](https://docs.python.org/3/library/venv.html) for isolated environments

## 2. Clone the Repository

```
git clone https://github.com/kanok-bs/llm_bs.git
cd class-1-chat
```

## 3. Create and Activate a Virtual Environment (optional but recommended)

```
python3.12 -m venv env-py312
source env-py312/bin/activate
```

## 4. Install Dependencies

```
pip install -r requirements.txt
```

## 5. Set Up Environment Variables

- Copy `.env` file if not present:
  - Make sure `.env` exists in the project root.
- Edit `.env` and set your OpenAI API key:

```
OPENAI_API_KEY=sk-...
```

## 6. Run the FastAPI Server

```
uvicorn main:app --reload
```

- The API will be available at: http://127.0.0.1:8000
- Interactive docs: http://127.0.0.1:8000/docs

## 7. Example Endpoints

- `POST /extract-task` — Extracts structured task info from text (requires OpenAI API key)
- `POST /prompt-examples` — Shows prompt engineering examples (no OpenAI key needed)
- `GET /health` — Health check

## 8. Stopping the Server

Press `Ctrl+C` in the terminal to stop the server.

---

For any issues, check the terminal output or review the code in `main.py`.
