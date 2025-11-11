# AI-Law-Intern-Submission

Minimal, fast-turn submission for the "AI legal assistant" internship task.
This package contains example training + inference code, a small RAG mock, a Gradio demo, test prompts, and a README checklist so you can upload something functional quickly.

## Contents
- `train.py`  -- example fine-tuning script using LoRA / QLoRA (fast-mode / sample-only)
- `inference.py` -- inference + retrieval mock that returns JSON `{input, output, citations}`
- `app.py` -- small Gradio demo to run locally or on a HF Space
- `requirements.txt` -- Python packages used
- `test_prompts.json` -- 20 test prompts (legal-style)
- `SHORT_EVAL.md` -- quick evaluation plan and hallucination check
- `LICENSE` -- MIT

## How to run (fast path for submission)
1. Create environment:
   ```bash
   python -m venv venv
   source venv/bin/activate   # or venv\Scripts\activate on Windows
   pip install -r requirements.txt
   ```
2. (Optional) Quick inference demo (no GPU required, will use CPU and a mocked retriever if models missing):
   ```bash
   python app.py
   ```
   Open the Gradio link (usually http://127.0.0.1:7860).

3. If you have GPU and want to fine-tune (takes time):
   - Follow comments inside `train.py`. The script contains `FAST_MODE = True` to run on a small subset in a minute or two for demonstration.

## Deliverables checklist (ready to submit)
- [x] GitHub / HF repo with code
- [x] `README.md` with training & inference steps
- [x] `train.py` (LoRA / QLoRA config - sample)
- [x] `inference.py` (returns JSON with citations)
- [x] `app.py` (Gradio demo)
- [x] `test_prompts.json` (20 prompts)
- [x] `SHORT_EVAL.md` (mini evaluation plan)
- [x] `requirements.txt`

## Notes / caveats (your honesty policy)
- This is a **fast-turn, demonstrative** submission. It is intentionally small-scale to finish quickly. Real production fine-tuning on Llama-3 variants requires access to the weights and sufficient GPU memory.
- The inference pipeline includes a simple embedding + nearest-neighbor retriever. Replace with a full FAISS index or the CourtListener API for better retrieval and verifiable citations.
