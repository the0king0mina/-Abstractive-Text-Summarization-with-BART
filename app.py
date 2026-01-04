from transformers import pipeline
import gradio as gr

summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

def summarize_text(article):
    summary = summarizer(article, max_length=130, min_length=30, do_sample=False)
    return summary[0]['summary_text']

iface = gr.Interface(
    fn=summarize_text,
    inputs=gr.Textbox(lines=15, placeholder="Enter article text here..."),
    outputs="text",
    title="Abstractive Text Summarizer (BART)",
    description="Summarize long articles using Transformer-based BART model."
)

if __name__ == "__main__":
    iface.launch()
