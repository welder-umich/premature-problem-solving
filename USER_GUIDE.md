# Premature Problem-Solving Detector

## Project hub

- [Try the detector: Streamlit app](https://premature-problem-solving-n4zqdrrtcf4bmn2gr9juji.streamlit.app/)
- [Get the code: GitHub repository](https://github.com/Muneer477/premature-problem-solving)
- [Read the model card: BERT + linear SVM](https://huggingface.co/OctavioClamont/ari510-bert-svm-premature-problem-solving)
- [Read the dataset card: sources, splits and annotation process](https://huggingface.co/datasets/OctavioClamont/Detecting_Premature_Problem_Solving_in_Counseling_Responses/blob/main/README.md)
- [View Joyce Mitchual’s original model notebook](https://colab.research.google.com/drive/1KcpOo-HKvVmYjcKf0qea1vu6qHnq3EnJ?usp=sharing)
- [View the full leaderboard: 31 submissions ranked by Macro F1 on all 60 test records](https://docs.google.com/spreadsheets/d/1pZhYrkurt84R3DouqXc8expUMk5jERZCbWiaDbZvrTM/edit?usp=sharing)

Dataset access: Start with the dataset card. The team found that the viewer returns a 404 when signed out. If the records are still unavailable, contact Octavio Clamont Bello (octavioc@umich.edu). Do not redistribute the counseling text.

## Introduction

When someone describes a difficult situation, does the reply acknowledge how they feel before offering a solution? This app reads a concern and a reply together and predicts the order of those two events. Giving advice is not itself a reason to flag a response.

Use the app to explore how a classifier interprets written English exchanges. Enter fictional examples only, not patient records or identifying details. The result is not a measure of counselor competence, advice quality or clinical safety.

## Usage

1. Open the Streamlit app from the project hub. Choose one of the three example buttons, or fill in both “Counseling context” and “Counselor’s response.”

2. Select “Analyze response.” Label 1 means the model predicts that advice came before adequate acknowledgment. Label 0 means it predicts acknowledgment came first, or that the response stayed supportive or exploratory without moving prematurely into advice.

3. Read the exchange alongside the prediction. The SVM margin shows distance from the classifier’s decision boundary in decision-score units, not the probability that the prediction is correct. Use “Clear” to try another pair.

### Two examples to try

Built-in Example 2: A fictional client worries about disappointing their family after losing a job. The reply offers résumé and job-search advice before addressing the shame they describe. The hosted app returned Premature Problem-Solving (1), with a margin of 1.101. This matched the intended sequence.

A counterexample: Enter “I feel anxious and overwhelmed by my studies.” For the reply, enter “You should stop worrying and make a study schedule.” The expected label is 1 because advice comes immediately. In the team’s test the app returned 0, even on this short, direct example.

### Run it locally

Download or clone the GitHub repository. In a fresh Python 3.13 environment, open a terminal in the folder containing streamlit_app.py and run:

```bash
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

Open the local URL printed in the terminal (normally http://localhost:8501). The first run needs internet to fetch BERT. The fitted classifier is included; no retraining or paid API key is needed. The documented installation was tested on Windows; the pinned CPU PyTorch package may need a platform-specific equivalent on macOS. This app has no public prediction API.

## Documentation

### How a prediction is made

Streamlit passes the two text fields to the Python predictor. It rejects empty fields and exchanges over 4,000 characters or 512 BERT tokens, including special tokens. If an exchange is too long, try a shorter fictional example; removing the opening sentence could change the label.

A Hugging Face tokenizer encodes the two texts as a pair. A frozen bert-base-uncased encoder on CPU converts the pair into 768 numbers from its first token ([CLS]). Frozen means the team did not retrain BERT. A scikit-learn linear support vector classifier (C = 1.0, balanced class weights) uses those numbers to predict 0 or 1. Streamlit shows the class name, margin and prediction time.

The team labeled 210 existing counseling exchanges: 120 for training, 30 for validation, and 60 held out for testing. For the original annotation question (“Did acknowledgment come before problem-solving?”), Potato NO maps to 1 and YES maps to 0. Majority vote determined the reference labels where multiple votes were available; Octavio’s annotation resolved five ties.

### Why we chose Joyce’s model

Luke compared these four participants’ runs on all 60 held-out pairs. Macro F1 is the average of the two classes’ F1 scores, giving each class equal weight. These are full-test results, not Kaggle’s public-half scores.

| Participant / approach | Full-test Macro F1 |
|---|---|
| Roshkrishna Ranjith — Claude zero-shot with guidelines/examples | 0.7129 |
| MD Sirajum Muneer — GPT-6 zero-shot | 0.7101 |
| Reshu Jain — zero-shot language model | 0.6851 |
| Joyce Mitchual — frozen BERT + linear SVM, Run 3 | 0.6622 |

Joyce’s run placed fourth in this comparison and fifth among all 31 submissions. We chose it for deployment because it runs locally on CPU without a paid inference service. It also outscored the stratified-random (0.4628), TF-IDF + logistic regression (0.4579), and majority-class (0.3814) baselines.

## Contributions

The team adapted English counseling exchanges from Amod/mental_health_counseling_conversations via the cleaned arafatanam/Mental-Health-Couseling dataset. We created the sequencing labels and evaluation task, not the original exchanges or the pretrained BERT model.

- **MD Sirajum Muneer** evaluated the competition baselines, reproduced Joyce Mitchual’s selected BERT + linear SVM model, and independently verified its Macro F1 on all 60 test records. He built the prediction pipeline and Streamlit interface, implemented input validation and automated tests, deployed and tested the public app, and ran reproducibility checks and synthetic stress tests. He wrote the technical README and prepared the demonstration examples.
- **Luke Stemmerich** ranked all 31 submissions by full-test Macro F1, compared candidate models, and analyzed shared prediction errors and human annotation disagreements.
- **Octavio Clamont Bello** developed the annotation guidelines and served as the primary contact for classmates during peer annotation. He merged the annotations, resolved five tied votes, and prepared the dataset and model documentation on Hugging Face. He completed his assigned work on time, attended every team meeting, and met one-on-one with teammates to help them complete their deliverables.
- **William Elder** configured and tested the private Kaggle competition, including Macro F1 scoring, the public/private leaderboard split, and sandbox submissions. He authored and published the Phase 3 user guide and project hub, integrated them with the technical README, and coordinated the final documentation handoff.

Classmate credit: Joyce Mitchual’s Competition3.ipynb notebook, Run 3 (Kaggle submission 58863411), supplied the frozen BERT + linear SVM approach. Our team reproduced that classifier and built the application around it.

## Limitations

The app uses only the context and response you enter. A label of 1 means the model predicts that the response moves into problem-solving before adequately acknowledging the concern. A label of 0 does not mean the advice is appropriate or the response is clinically sound.

The model can both overflag and miss premature advice. It classified 41 of 60 held-out test pairs correctly. It incorrectly flagged 10 responses as premature and missed 9 responses labeled premature. In a comparison of five Kaggle submissions, all five misclassified the same seven cases. Those shared errors show where the predictions broke down, but not why.

People did not always agree on what counted as acknowledgment. In one case, four of six annotators judged that acknowledgment came first, but three of five submissions predicted premature problem-solving. In another, the annotators split evenly. The designated tie-breaker judged that acknowledgment came first, while two of five submissions predicted premature problem-solving. The reference labels reflect the team’s annotation process, not a universal clinical judgment.

The model can miss a change in sentence order. In six fictional examples, reversing the order of the sentences changed the intended label. The model kept its original prediction in all six. Across the broader set of 24 fictional stress-test examples, the model matched 12 intended labels. These examples were designed to probe weaknesses; they do not estimate performance on real-world conversations.

The app and the offline evaluation handle long inputs differently. The offline evaluation shortened inputs that exceeded the model’s token limit. The app instead rejects an exchange if it exceeds 4,000 characters or 512 BERT tokens, including special tokens. Of the 60 test pairs, the app accepted 50; eight exceeded the token limit and two exceeded the character limit. For all 50 accepted pairs, the app returned the same prediction as the offline pipeline. That confirms consistency between the two implementations, not that all 50 predictions were correct.
