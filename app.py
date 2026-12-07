"""Run the ISOM5160 web request text classifier in Streamlit."""

import logging
import os
from pathlib import Path

import streamlit as st
from transformers import Pipeline, pipeline

PATCH = "v1"
MAX_INPUT_CHARACTERS = 20_000
DEFAULT_MAX_TOKENS = 128
MODEL_LABELS = {0: "benign", 1: "payload"}
DISPLAY_LABELS = {"benign": "Benign", "payload": "Potential attack (payload)"}
LOGGER = logging.getLogger(__name__)


def get_secret(name: str) -> str | None:
    """Read the Streamlit Secrets entry keyed by name.

    Return the trimmed string, or None if the entry or Secrets file is
    missing, the value is blank, or the entry contains a non-string value.
    """
    try:
        value = st.secrets.get(name)
    except FileNotFoundError:
        return None

    if isinstance(value, str):
        return value.strip() or None
    return None


@st.cache_resource(show_spinner=False)
def load_classifier(model_source: str, token: str | None) -> Pipeline:
    """Load the fine-tuned model and tokenizer into a cached CPU pipeline.

    model_source is a Hugging Face repository ID or a local model directory.
    token authorizes Hub downloads, and None requests anonymous access.
    Return the classifier after checking the label map against the dataset.
    """
    classifier = pipeline(
        "text-classification",
        model=model_source,
        tokenizer=model_source,
        device="cpu",
        model_kwargs={"low_cpu_mem_usage": False},
        token=token or False,
        trust_remote_code=False,
    )
    labels = {
        index: label.casefold()
        for index, label in classifier.model.config.id2label.items()
    }
    if labels != MODEL_LABELS:
        raise ValueError("The model must map 0 to benign and 1 to payload.")
    return classifier


def classify_text(classifier: Pipeline, text: str) -> tuple[str, float, bool]:
    """Classify one request or log entry with a loaded classifier pipeline.

    text is the original input from the form. Return the display label,
    the model confidence as a fraction from 0 to 1, and whether the input
    exceeded the character or token limit.
    """
    bounded_text = text[:MAX_INPUT_CHARACTERS]
    model_limit = getattr(
        classifier.model.config, "max_position_embeddings", DEFAULT_MAX_TOKENS
    )
    token_limit = min(classifier.tokenizer.model_max_length, model_limit)
    token_ids = classifier.tokenizer(
        bounded_text, truncation=True, max_length=token_limit + 1, verbose=False
    )["input_ids"]
    truncated = len(text) > MAX_INPUT_CHARACTERS or len(token_ids) > token_limit

    prediction = classifier(bounded_text, truncation=True, max_length=token_limit)[0]
    label = DISPLAY_LABELS[prediction["label"].casefold()]
    return label, float(prediction["score"]), truncated


def main() -> None:
    """Render the app and classify a submitted request or log entry."""
    print(f"Patch {PATCH}", flush=True)
    st.set_page_config(page_title="Web Attack Detection")
    st.title("Web Attack Detection")

    student_id = get_secret("STUDENT_ID") or os.getenv("STUDENT_ID")
    st.text(f"Student ID: {student_id or 'Pending configuration'}")
    st.caption("Teaching prototype only. Production systems require dedicated security controls.")

    hub_id = get_secret("HF_MODEL_ID") or os.getenv("HF_MODEL_ID")
    local_dir = os.getenv("HW3_LOCAL_MODEL_DIR")
    model_source = hub_id
    if not model_source and local_dir and Path(local_dir).is_dir():
        model_source = str(Path(local_dir).resolve())
    if not model_source:
        st.warning("Set the Hugging Face model ID to enable classification.")

    with st.form("classify_request"):
        text = st.text_area(
            "Request or log text",
            placeholder="GET /catalog?page=2 HTTP/1.1",
            height=160,
        )
        submitted = st.form_submit_button("Classify", disabled=not model_source)

    if not submitted:
        return
    if not text.strip():
        st.warning("Enter a request or log entry to classify.")
        return

    try:
        token = get_secret("HF_TOKEN") if hub_id else None
        with st.spinner("Loading the model…"):
            classifier = load_classifier(model_source, token)
    except Exception as error:
        LOGGER.warning("Model loading failed (%s)", type(error).__name__)
        st.error("The model could not be loaded. Check the model ID and repository access.")
        return

    try:
        label, confidence, truncated = classify_text(classifier, text)
    except Exception as error:
        LOGGER.warning("Classification failed (%s)", type(error).__name__)
        st.error("The request could not be classified. Try a shorter entry.")
        return

    if truncated:
        st.info("The input exceeded the model limit. The prediction uses the beginning of the entry.")
    prediction_column, confidence_column = st.columns(2)
    prediction_column.metric("Prediction", label)
    confidence_column.metric("Model confidence", f"{confidence:.1%}")


if __name__ == "__main__":
    main()
