"""Inference script: loads LoRA weights if present, otherwise runs a mocked model.
Returns a JSON-like dict: {input, output, citations}.
"""
import os, json
from pathlib import Path

# Try to import heavy libraries; if missing, fallback to mock
try:
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from sentence_transformers import SentenceTransformer, util
    import torch
    REAL_ENV = True
except Exception as e:
    REAL_ENV = False

# Simple local "document store" for demo (replace with CourtListener dataset retrieval)
DOCS = [
    { "id": "case_001", "title": "Smith v. Jones (Negligence)", "text": "Negligence requires duty, breach, causation, and damages." },
    { "id": "case_002", "title": "State v. Doe (Contract)", "text": "A contract requires offer, acceptance, and consideration." },
    { "id": "statute_001", "title": "Civil Code Section 12", "text": "Statute text: examples and definitions." }
]

def retrieve_top_doc(query):
    """Very small in-memory search: pick the doc with the most overlapping words."""
    qwords = set(query.lower().split())
    best = None; best_score = -1
    for d in DOCS:
        score = len(qwords.intersection(set(d['text'].lower().split())))
        if score > best_score:
            best_score = score; best = d
    return best

def load_model():
    # If a demonstration LoRA checkpoint exists, we pretend to load it.
    demo_path = Path('outputs/lora_fast_demo/pytorch_lora_weights.bin')
    if demo_path.exists():
        print('Found demo LoRA weights; will use mock model that echoes context.')
        return None  # mock
    if not REAL_ENV:
        print('Transformer libraries not available in this environment. Using mock model.')
        return None
    # Real model loading skeleton (requires model files and GPU)
    try:
        model_name = 'meta-llama/Llama-3.2-3B-Instruct'
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name, device_map='auto')
        return (tokenizer, model)
    except Exception as e:
        print('Failed to load real model:', e)
        return None

MODEL = load_model()

def answer_legal_question(query):
    doc = retrieve_top_doc(query)
    if MODEL is None:
        # Compose an answer using the retrieved doc (mocked but deterministic)
        answer = f"Based on {doc['title']}: {doc['text']}\n\nShort answer: {doc['text'][:120]}"
        citations = [ { 'id': doc['id'], 'title': doc['title'], 'snippet': doc['text'][:200] } ]
        return {'input': query, 'output': answer, 'citations': citations}
    else:
        tokenizer, model = MODEL
        prompt = f"Use the following document to answer:\n{doc['text']}\nQuestion: {query}\nAnswer:"
        inputs = tokenizer(prompt, return_tensors='pt').to(model.device)
        gen = model.generate(**inputs, max_new_tokens=200)
        out = tokenizer.decode(gen[0], skip_special_tokens=True)
        citations = [ { 'id': doc['id'], 'title': doc['title'], 'snippet': doc['text'][:200] } ]
        return {'input': query, 'output': out, 'citations': citations}

if __name__ == '__main__':
    import sys, argparse
    p = argparse.ArgumentParser()
    p.add_argument('--q', type=str, default='What is negligence?')
    args = p.parse_args()
    res = answer_legal_question(args.q)
    print(json.dumps(res, indent=2))
