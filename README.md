# Premature Problem-Solving Detector

**ARI 510 · Group 5 · University of Michigan–Flint**

A browser-based binary text classifier that predicts whether a counseling response offers solution-directed guidance before adequately acknowledging a person's emotional concern. For research and educational purposes only; use fictional inputs, never confidential or real patient information.

[Read the user guide and project links](./USER_GUIDE.md)

## Use the application

[Open the Streamlit application](https://premature-problem-solving-n4zqdrrtcf4bmn2gr9juji.streamlit.app/)

1. Enter the person's concern in **Counseling context**.
2. Enter the counselor's reply in **Counselor's response**.
3. Select **Analyze response** to see the predicted class, SVM confidence indicator and prediction time.

The three optional fictional examples (emotional acknowledgment, advice before acknowledgment, and exploratory response) simply populate the input fields. No example or mode selection is required. The model always performs the same binary classification. The system accepts English text, up to 4,000 combined characters and 512 BERT tokens.

**Output:** `1` = Premature Problem-Solving (guidance before adequate emotional acknowledgment); `0` = Not Premature Problem-Solving (acknowledgment before guidance, or supportive/exploratory response without premature guidance). Advice alone is not automatically premature. The absolute SVM decision score is an uncalibrated confidence indicator: larger values indicate greater separation from the decision boundary in decision-score units, not a calibrated probability or percentage. Do not interpret it as clinical confidence or a guarantee of correctness.

## Run locally

Use Python 3.13 on a supported CPU platform. From the repository directory, run these two commands:

```sh
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

Open http://localhost:8501. On first inference, the app downloads public BERT weights and tokenizer from Hugging Face. Internet access is needed for that first download; inference runs locally thereafter. The trusted trained SVM is bundled as `joyce_svm.joblib`; no API key, paid LLM service, or retraining is required. CPU-only PyTorch wheels are intended for supported Linux/Windows platforms; other platforms may require an equivalent CPU build.

## System design

```mermaid
flowchart TD
  A[Context and response] --> B[Validate inputs and tokenize as a pair]
  B --> C[Frozen BERT base uncased]
  C --> D[768-dimensional CLS embedding]
  D --> E[Trained linear-kernel SVC]
  E --> F[Predicted class and SVM decision margin]
```

Adapted from **Joyce Mitchual, Competition3.ipynb, Run 3**. The original approach uses frozen `bert-base-uncased` CLS embeddings, paired-text tokenization, a maximum length of 512 tokens and SVC with a linear kernel, C=1.0, balanced class weights and random_state=42. It was fitted on 120 training records. Reproducing the notebook yielded the original validation Macro F1 of **0.71291866** (30 records), with accuracy **0.73333333** (22/30 correct). The original classifier and prediction pipeline are preserved in this interface revision. The BERT model revision is configured as `main`, so the upstream checkpoint could change in the future. The classifier artifact is identical to the one published in the linked Hugging Face model repository after decompression.

### Deployment observations

The Streamlit deployment produced live predictions without login in Chrome Incognito. The public interface produced prediction times of 78.05 ms, 94.24 ms and 194.08 ms on the three demonstration examples below, excluding initial model loading and request waiting. These are individual observations, not a latency benchmark. Streamlit Community Cloud may sleep after inactivity; maintain and verify availability from the presentation start until at least 48 hours afterward. No external prediction API is provided or required by the assignment.

## Verified evaluation results

The original Run 3 validation result was reproduced exactly. For full-test evaluation, the 60 reproduced predictions were joined to the competition host's ground-truth `solution.csv` by unique `id`. All IDs matched one-to-one; both label columns were binary. Macro F1 was calculated over all 60 records together, not by averaging the two leaderboard scores. Test labels were not used to train or tune the classifier.

| Evaluation split | Records | Macro F1 | Accuracy |
|---|---:|---:|---:|
| Validation | 30 | 0.71291866 | 73.33% |
| Public test | 30 | 0.67032967 | — |
| Private test | 30 | 0.65277778 | — |
| Full test | 60 | **0.66222222** | **68.33% (41/60)** |

The reproduced full-test Macro F1 matches Joyce's reported Run 3 score to the reported precision (0.662222). The validation confusion matrix was `[[7, 5], [3, 15]]`. The full-test confusion matrix below uses rows for actual labels and columns for predicted labels, in class order 0, 1.

| Actual / Predicted | 0 — Not Premature | 1 — Premature |
|---|---:|---:|
| 0 — Not Premature | 13 | 10 |
| 1 — Premature | 9 | 28 |

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| 0 — Not Premature | 0.590909 | 0.565217 | 0.577778 | 23 |
| 1 — Premature | 0.736842 | 0.756757 | 0.746667 | 37 |
| Macro average | 0.663876 | 0.660987 | 0.662222 | 60 |

### Independently verified model comparison (subset)

All of the following scores were recomputed on the same full test set from available submission CSVs. This table is a verified subset, not the complete Step 0 competition leaderboard.

| Approach | Full-test Macro F1 | Full-test accuracy | Practical deployment consideration |
|---|---:|---:|---|
| GPT-6 zero-shot (original ChatGPT experiment) | 0.710145 | 71.67% | Automatic standalone inference requires compatible model/API access; original exact variant was not recorded |
| **Frozen BERT + Linear SVM (selected; Joyce Mitchual, Run 3)** | **0.662222** | **68.33%** | CPU inference verified; no paid prediction API; requires pretrained BERT weights |
| Stratified random baseline | 0.462797 | 51.67% | Lightweight but ignores input content |
| TF-IDF + Logistic Regression | 0.457884 | 48.33% | Lightweight and independent of external inference APIs |
| Majority baseline | 0.381443 | 61.67% | Constant prediction; does not analyze input content |

The team chose BERT + Linear SVM. Its Macro F1 is 0.047923 (4.79 percentage points) below the original GPT-6 result, but we demonstrated working independent CPU inference, a public no-cost hosting deployment, and a fresh local installation. The GPT-6 scores refer to the original manual zero-shot predictions, not to a separately evaluated deployed API version. See the [user guide](./USER_GUIDE.md) for the full leaderboard and cross-model error analysis.

The private ground-truth file and record-level predictions are not included in this public repository. Only aggregate evaluation results are reported.

## Reproducibility checks

On December 6, 2026, a fresh repository download was installed on Windows using Python 3.13.0 and a new virtual environment. All required dependencies installed successfully, including CPU-only PyTorch. Running `python -m unittest test_app.py -v` completed both tests successfully (`Ran 2 tests in 26.956s`, `OK`). These tests cover the three example inputs and invalid text type, empty input, excessive character length and excessive token length. The examples test checks valid output format and nonnegative margins; it does not assert perfect classification accuracy. A local Streamlit launch and live prediction were also verified: the emotional acknowledgment example returned Not Premature with a margin of 0.879 and inference time of 76.63 ms. Initial BERT loading warnings about unused pretraining heads are expected for feature extraction. The token-length warning during the invalid-input test did not cause a crash.

Public access without login was tested in Chrome Incognito. Live predictions were also tested after the interface revision. All three original optional example buttons were tested; all populated the inputs and returned predictions. The revised advice-before-acknowledgment example returned Premature Problem-Solving (1) on the public app. The application must stay accessible through at least 48 hours after presentations.

### Local application parity check (December 6, 2026)

A separate local diagnostic compared the current prediction pipeline against the 60 reproduced submission predictions. Of 50 accepted records, all 50 matched (0 mismatches); 17 were predicted Not Premature and 33 Premature. Ten records were rejected by input validation: eight exceeded 512 BERT tokens and two exceeded 4,000 combined characters. The original evaluation pipeline truncates long token sequences, whereas the application rejects excessive inputs. Thus the full-test Macro F1 above describes the original evaluation pipeline, not the accepted subset or the public interface's coverage. The 100% agreement is prediction parity, not classification accuracy. No private test records or record-level results are published.

### Exploratory fictional stress test (December 6, 2026)

A separate, AI-assisted stress test used 24 fictional counseling exchanges across six topics, balanced by proposed expected class (12 per class). All 24 were accepted by the local application. The model classified 12/24 correctly (50.00%), predicting class 0 twice and class 1 22 times. The confusion matrix (rows expected, columns predicted, class order 0, 1) was `[[1, 11], [1, 11]]`.

| Response structure | Correct / total |
|---|---:|
| Short direct advice | 5/6 |
| Short acknowledgment before advice | 1/6 |
| Longer advice before acknowledgment | 6/6 |
| Longer acknowledgment before advice | 0/6 |

The six longer pairs used identical sentences in reversed order. None of the six pairs changed predicted class, and none had both predictions correct. This suggests limited sensitivity to acknowledgment/advice ordering in these examples. The small, deliberately constructed set has proposed labels rather than independent human annotations and is not a representative benchmark. Its results do not replace the official full-test metrics. The model, weights, classification logic and input validation remain unchanged. The revised example button uses a correctly classified fictional case from this stress test and is not independent evidence of generalization.

## Demonstration examples

These fictional examples were manually tested on the public deployment on December 6, 2026. Both output classes and an incorrect prediction are included. The advice-before-acknowledgment example was selected after the exploratory stress test for the revised second example button; the earlier direct-advice failure is retained here for transparency and the presentation.

| Context | Response | Expected class | Observed prediction | Inference time |
|---|---|---|---|---:|
| I feel lonely and depressed after moving to a new city. | That sounds like a difficult transition. Can you tell me more about how you have been feeling? | Not Premature (0) | Not Premature (0) | 94.24 ms |
| I feel anxious and overwhelmed by my studies. | You should stop worrying and make a study schedule. | Premature (1) | Not Premature (0) | 78.05 ms |
| I lost my job last week. I feel ashamed and worried that I will disappoint my family. | Update your resume with your recent responsibilities and make a list of jobs that match your experience. Set aside a regular time to look for openings. You could also contact a former colleague for suggestions about employers. Losing a job can bring a painful sense of shame and uncertainty. It sounds especially hard to carry the fear that your family might be disappointed in you. | Premature (1) | Premature (1) | 194.08 ms |

The expected labels follow the task's sequencing rule; these examples are synthetic demonstrations, not additional labeled test-set results.

## Project links

- [Live application](https://premature-problem-solving-n4zqdrrtcf4bmn2gr9juji.streamlit.app/)
- [Hugging Face model card and classifier](https://huggingface.co/OctavioClamont/ari510-bert-svm-premature-problem-solving)
- [Hugging Face dataset repository](https://huggingface.co/datasets/OctavioClamont/Detecting_Premature_Problem_Solving_in_Counseling_Responses)

## Repository contents

| File | Purpose |
|---|---|
| `streamlit_app.py` | Browser UI, optional examples and input validation |
| `predictor.py` | Model loading, paired-text BERT feature extraction, prediction and timing |
| `joyce_svm.joblib` | Trusted fitted SVM classifier |
| `model_config.json` | BERT model and tokenizer configuration |
| `requirements.txt` | Pinned Python dependencies |
| `test_app.py` | Model and invalid-input checks |

Run `python -m unittest test_app.py` after installing dependencies. Tests require initial model downloads. For deployment, use Streamlit Community Cloud with `streamlit_app.py` as the entry point and Python 3.13. No secrets are required.

## Limitations and responsible use

- This model predicts one sequencing behavior in a text pair, not clinical quality, diagnosis, safety, counselor competence or treatment effectiveness.
- Only English text is supported. Excessively long inputs are rejected rather than silently truncated.
- The training set contains only 120 labeled examples; the validation and test sets contain 30 and 60 examples. Full-test error analysis of this classifier alone shows 9 missed premature responses and 10 false alarms. This does not establish error patterns shared across other models or annotator disagreement. The SVM margin is not a calibrated probability, and the system can make confident-looking mistakes.
- The updated cloud application incorrectly classified the response “You should stop worrying and make a study schedule” to “I feel anxious and overwhelmed by my studies” as Not Premature. A possible explanation is that the model learns imperfect patterns from a small dataset rather than explicitly enforcing the order of acknowledgment and guidance.
- The exploratory stress test above found that none of six longer sentence-order swaps changed the predicted label. Advice-related lexical cues may contribute, but the mechanism has not been established.
- No flagging or application-level input logging is implemented. The hosting provider may have its own operational logs. Only use fictional inputs.
- Do not publish the original counseling records or private test labels without appropriate permission. The team must ensure data, trained-artifact and code redistribution complies with the applicable licenses and course permissions. BERT model and license information: https://huggingface.co/google-bert/bert-base-uncased.

## Project status and attribution

The team selected frozen BERT + Linear SVM as its final approach, adapted from Joyce Mitchual's competition submission (Run 3). Sirajum Muneer reproduced the approach and built/deployed the application with AI coding assistance. The selection prioritizes independent CPU inference, reproducibility, and avoiding paid LLM APIs. The full-test Macro F1 has been independently verified as 0.66222222 on all 60 test records, matching the reported Run 3 result. The fresh Windows installation and local prediction test succeeded. The final model selection was confirmed by the team.
