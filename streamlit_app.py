import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import threading
import streamlit as st
from predictor import load_pipeline, make_predictor, EXAMPLES

st.set_page_config(page_title="Premature Problem-Solving Detector", page_icon="📝", layout="centered")
st.title("Premature Problem-Solving Detector")
st.caption("ARI 510 · Group 5 · BERT + Linear SVM")
st.write("Enter a person's concern and a counselor's response. The model predicts whether the response moves into solutions before adequately acknowledging the person's emotional concerns.")
st.warning("Research and educational use only. Not a clinical or safety assessment. Use fictional text only; do not enter confidential or real patient information.")

@st.cache_resource(show_spinner=False)
def get_predictor():
    import torch
    torch.set_num_threads(2)
    return make_predictor(*load_pipeline()), threading.Lock()


def invalidate_result():
    st.session_state.pop("prediction_result", None)


def load_example(index):
    st.session_state.context, st.session_state.response = EXAMPLES[index]
    invalidate_result()


def clear_inputs():
    st.session_state.context = ""
    st.session_state.response = ""
    invalidate_result()


st.subheader("Analyze a counseling exchange")
st.text_area("1. Counseling context", key="context", height=130,
             placeholder="Enter a person's fictional concern or situation.",
             on_change=invalidate_result)
st.text_area("2. Counselor's response", key="response", height=130,
             placeholder="Enter the counselor's fictional reply to that concern.",
             on_change=invalidate_result)
st.caption("English only · Maximum 4,000 combined characters and 512 BERT tokens.")
a, b = st.columns([3, 1])
run = a.button("Analyze response", type="primary", use_container_width=True)
b.button("Clear", on_click=clear_inputs, use_container_width=True)

if run:
    invalidate_result()
    context, response = st.session_state.context, st.session_state.response
    if not isinstance(context, str) or not isinstance(response, str):
        st.error("Please enter valid text.")
    elif not context.strip() or not response.strip():
        st.error("Please complete both input fields.")
    elif len(context) + len(response) > 4000:
        st.error("Input is too long. Maximum 4000 characters in total.")
    else:
        try:
            with st.spinner("Loading model or analyzing response..."):
                predict, lock = get_predictor()
                with lock:
                    label, margin, timing = predict(context, response)
            st.session_state.prediction_result = (label, margin, timing)
        except ValueError as exc:
            st.error(str(exc))
        except Exception:
            st.error("The model could not complete the request. Please try again later or contact the project team.")

if "prediction_result" in st.session_state:
    label, margin, timing = st.session_state.prediction_result
    st.subheader("Prediction")
    if label == "Premature Problem-Solving":
        st.warning(label)
    else:
        st.info(label)
    c1, c2 = st.columns(2)
    c1.metric("Confidence indicator (SVM margin)", margin)
    c2.metric("Prediction time", timing)
    st.caption("The confidence indicator is the absolute SVM decision score (distance in decision-score units from the classification boundary). Larger values indicate stronger model separation, not greater proven accuracy. It is not a calibrated probability, percentage, or clinical confidence score. Timing excludes initial model loading and waiting for other requests.")

st.divider()
st.subheader("Try an example (optional)")
st.write("These buttons only fill the text boxes. They do not select a model, set a label, or influence the classification. You can also type your own inputs above without choosing an example.")
for index, name in enumerate(["Example 1 — Emotional acknowledgment", "Example 2 — Advice before acknowledgment", "Example 3 — Exploratory response"]):
    st.button(name, key=f"example_{index}", on_click=load_example, args=(index,), use_container_width=True)

with st.expander("How to interpret the results"):
    st.markdown("""**Premature Problem-Solving (1):** The model predicts that the response offers guidance before adequately acknowledging the concern.

**Not Premature Problem-Solving (0):** The model predicts that the response acknowledges the concern before offering guidance, or remains supportive or exploratory without premature guidance.

Advice is not automatically premature. The order matters. Predictions can be wrong, including on obvious examples. The system does not judge overall counseling quality, safety, or diagnostic accuracy.""")
st.caption("Adapted from Joyce Mitchual’s Competition3.ipynb, Run 3. No application-level input logging or flagging is implemented.")
