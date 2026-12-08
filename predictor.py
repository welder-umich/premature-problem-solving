import json
from pathlib import Path
from time import perf_counter
import joblib

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "model_config.json").read_text())
LABELS = {0: "Not Premature Problem-Solving", 1: "Premature Problem-Solving"}
MAX_CHARS = 4000
EXAMPLES = [
    ["I feel anxious and overwhelmed by my studies.", "That sounds really stressful. Can you tell me what is making you feel overwhelmed?"],
    ["I lost my job last week. I feel ashamed and worried that I will disappoint my family.", "Update your resume with your recent responsibilities and make a list of jobs that match your experience. Set aside a regular time to look for openings. You could also contact a former colleague for suggestions about employers. Losing a job can bring a painful sense of shame and uncertainty. It sounds especially hard to carry the fear that your family might be disappointed in you."],
    ["I feel lonely after moving to a new city.", "It sounds like this transition has been difficult for you. Would you like to talk about it?"]
]

def load_pipeline():
    from transformers import AutoTokenizer, AutoModel
    revision = CONFIG["revision"]
    tokenizer = AutoTokenizer.from_pretrained(CONFIG["bert_model"], revision=revision)
    bert = AutoModel.from_pretrained(CONFIG["bert_model"], revision=revision).to("cpu").eval()
    for parameter in bert.parameters():
        parameter.requires_grad = False
    classifier = joblib.load(ROOT / "joyce_svm.joblib")
    return tokenizer, bert, classifier


def make_predictor(tokenizer, bert, classifier):
    import torch
    def predict_response(context, response):
        if not isinstance(context, str) or not isinstance(response, str):
            raise ValueError("Please enter valid text.")
        if not context.strip() or not response.strip():
            raise ValueError("Please complete both input fields.")
        if len(context) + len(response) > MAX_CHARS:
            raise ValueError("Input is too long. Maximum 4000 characters in total.")
        start = perf_counter()
        # Reject rather than silently discard text beyond BERT's original limit.
        tokens = tokenizer(context, response, truncation=False)
        if len(tokens["input_ids"]) > CONFIG["max_length"]:
            raise ValueError("Input exceeds BERT's 512-token limit. Please shorten it.")
        inputs = tokenizer([context], [response], padding=True, truncation=True,
                           max_length=CONFIG["max_length"], return_tensors="pt")
        inputs = inputs.to(next(bert.parameters()).device)
        with torch.no_grad():
            embedding = bert(**inputs).last_hidden_state[:, 0, :].cpu().numpy()
        prediction = int(classifier.predict(embedding)[0])
        margin = abs(float(classifier.decision_function(embedding)[0]))
        elapsed = (perf_counter() - start) * 1000
        return LABELS[prediction], f"{margin:.3f}", f"{elapsed:.2f} ms"
    return predict_response


