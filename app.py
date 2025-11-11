"""Gradio demo app. Run `python app.py` and open the local link.
Returns plain text with a citation list appended.
"""
from inference import answer_legal_question
import gradio as gr

def run(q):
    res = answer_legal_question(q)
    text = f"Answer:\n{res['output']}\n\nCitations:\n"
    for c in res['citations']:
        text += f"- {c['id']}: {c['title']} -- {c['snippet']}\n"
    return text

demo = gr.Interface(fn=run, inputs='text', outputs='text', title='AI Legal Assistant (Demo)')
if __name__ == '__main__':
    demo.launch()
