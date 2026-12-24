# RAG Dataset Chatbot

A chatbot that answers questions only from a supplied CSV/JSON dataset. If the answer is not there, it replies:
"I could not find this information in the provided dataset."

## Architecture
Question → all-MiniLM-L6-v2 embedding → ChromaDB cosine search → top-k records → grounded prompt → LLM (Groq or Ollama) → Streamlit

## Setup
Needs Python 3.10 or newer. The first run downloads the embedding model, so it needs internet.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Choose one LLM:
- **Groq:** create a key at https://console.groq.com/keys, copy `.env.example` to `.env`, and paste the key.
- **Ollama (local):** install Ollama, run `ollama pull llama3.2`, and pick "Ollama" in the sidebar.

## Run
```bash
streamlit run app.py
python evaluate.py --retrieval-only   # check retrieval, no LLM needed
python evaluate.py --delay 15         # full test, writes test_report.md
```

## Dataset
`data/college_faq.csv` is the [SMU FAQ Dataset](https://huggingface.co/datasets/sathyaaaaaaaaaaaaaaaaaaaaaaaa/SMU_FAQDataset)
from Hugging Face (MIT licence), curated by Tooba Javed from the FAQ pages of Saint Mary's University.
It has 250 question-answer records. Some answers, such as dates and fees, may be out of date.

## How hallucination is limited
1. If no record reaches the minimum similarity, the app refuses without calling the LLM.
2. The system prompt allows only the retrieved context, requires the refusal sentence, and says that a related record is not enough.
3. Temperature is 0, and the retrieved records are shown so answers can be checked.

These reduce hallucination but cannot guarantee it, so the test report is also reviewed by hand.

## Files
| File | Purpose |
|---|---|
| `rag.py` | Loading, cleaning, chunking, embeddings, ChromaDB, retrieval, LLM calls |
| `app.py` | Chat UI, sources and scores, history, upload, model choice, evaluation tab |
| `evaluate.py` | Test runner and report generator |
| `test_questions.csv` | 12 factual, paraphrased and out-of-dataset questions |
| `test_report.md` | Expected and actual answers with grounding check |

## Limitations
- Chat history is displayed, but each question is answered on its own, so follow-up questions may fail.
- Similarity alone cannot reject related but unanswered questions; the LLM prompt handles those.
- Each row is one chunk. The embedding model reads only the start of very long rows.
- The automatic answer check only looks for keywords.

## Screenshots

### Factual question with sources
![Factual answer](screenshots/factual.png)

### Paraphrased question
![Paraphrased answer](screenshots/paraphrased.png)

### Out-of-dataset question
![Refusal](screenshots/refusal.png)

### Evaluation tab
![Evaluation](screenshots/evaluation.png)