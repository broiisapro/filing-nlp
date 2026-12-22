"""A web page that says what an SEC 8-K filing is about.

    uv run streamlit run demo/app.py --server.address 127.0.0.1 --browser.gatherUsageStats false

Arguments for the page go after `--`, for example `-- --model path/to/model-folder`.
`--model` is `stub` (the default, with fixed answers) or a saved model folder.
`--data` is the folder of saved filings, `data` by default. A filing asked for by accession
number that is not saved there is downloaded from SEC, which needs SEC_USER_AGENT.
With `--data tests/fixtures/sec` the filings used by the tests can be tried without a network.
"""

import argparse

import streamlit as st

from filing_nlp.schemas import load_labels
from filing_nlp.serve.classify import Classifier, Result, open_classifier
from filing_nlp.serve.model import STUB

PASTE = "Pasted text"
ACCESSION = "Accession number"


@st.cache_resource(show_spinner="Loading the model...")
def load(model: str, data: str | None) -> Classifier:
    return open_classifier(model, data=data)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="streamlit run demo/app.py --")
    parser.add_argument("--model", default=STUB, help="`stub` or a saved model folder")
    parser.add_argument("--data", help="the folder of saved filings")
    return parser.parse_args()


def show(classifier: Classifier, result: Result) -> None:
    names = {label.key: label.short_name for label in load_labels()}
    if result.probabilities is not None:
        st.subheader("Labels")
        for key in result.labels:
            st.text(names[key])
        if not result.labels:
            st.text("No label reached its threshold.")

        st.subheader("Probability of every label")
        st.dataframe(
            {
                "Label": [names[key] for key in classifier.labels],
                "Probability": [result.probabilities[key] for key in classifier.labels],
                "Threshold": [classifier.thresholds[key] for key in classifier.labels],
                "Given": ["yes" if key in result.labels else "" for key in classifier.labels],
            },
            column_config={
                "Probability": st.column_config.ProgressColumn(
                    format="%.3f", min_value=0.0, max_value=1.0
                ),
                "Threshold": st.column_config.NumberColumn(format="%.3f"),
            },
            hide_index=True,
            height="content",
        )

    st.subheader("Cleaned text given to the model")
    with st.container(height=300 if len(result.text) > 1000 else "content", border=True):
        # `st.text` reads neither markdown nor HTML, so the text is shown as it is.
        st.text(result.text)


def page() -> None:
    st.set_page_config(page_title="filing-nlp")
    st.title("What is this 8-K about?")
    args = arguments()
    classifier = load(args.model, args.data)
    if args.model == STUB:
        st.warning(
            "The stub model is in use. Its answers are fixed and are not predictions: "
            "every text gets the same probabilities."
        )
    st.text(f"Model: {classifier.version}")

    source = st.radio("What to classify", [PASTE, ACCESSION], horizontal=True)
    with st.form("input"):
        if source == PASTE:
            entered = st.text_area("Text of the filing", height=200)
        else:
            entered = st.text_input("Accession number", placeholder="0000320193-25-000007")
        asked = st.form_submit_button("Classify")
    if asked:
        if source == PASTE:
            [result] = classifier.classify_texts([entered])
        else:
            [result] = classifier.classify_accessions([entered.strip()])
        show(classifier, result)


page()
