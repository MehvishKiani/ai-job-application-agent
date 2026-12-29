
import streamlit as st

from utils.cv_parser import extract_cv_text


st.set_page_config(
    page_title="AI Job Application Agent",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 AI Job Application Agent")

st.write(
    "Your intelligent assistant for CV analysis "
    "and job applications."
)

st.divider()

st.header("1. Upload Your CV")

uploaded_cv = st.file_uploader(
    "Upload your CV in PDF format",
    type=["pdf"]
)

if uploaded_cv is not None:

    try:
        cv_text = extract_cv_text(uploaded_cv)

        st.success("CV uploaded and processed successfully!")

        st.subheader("Extracted CV Information")

        st.text_area(
            "CV Content",
            cv_text,
            height=300
        )

    except Exception as error:
        st.error(f"Error processing CV: {error}")


st.divider()

st.header("2. Enter Job Description")

job_description = st.text_area(
    "Paste the job description here",
    height=200,
    placeholder="Paste your target job description..."
)

if st.button("Analyze Job", type="primary"):

    if uploaded_cv is None:
        st.warning("Please upload your CV first.")

    elif not job_description.strip():
        st.warning("Please enter a job description.")

    else:
        st.info("CV and job description are ready for analysis!")

st.divider()

st.caption("AI Job Application Agent | Python Project")
