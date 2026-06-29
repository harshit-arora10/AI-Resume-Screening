# 1. AI-Powered Resume Screening Tool 
import streamlit as st
import spacy
import PyPDF2
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re
import os

# Load spaCy model
nlp = spacy.load("en_core_web_sm")

# Extract text from PDF
def extract_text_from_pdf(pdf_file):
    pdf_reader = PyPDF2.PdfReader(pdf_file)
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text() or ""
    return text

# Clean text
def clean_text(text):
    text = re.sub(r'\s+', ' ', text)
    return text.strip().lower()

# Process resume with spaCy (extract entities, tokens etc.)
def process_resume(text):
    doc = nlp(text)
    tokens = [token.lemma_ for token in doc if not token.is_stop and not token.is_punct]
    return " ".join(tokens)

# Compare resumes with job description
def rank_resumes(job_desc, resumes):
    all_docs = [job_desc] + resumes
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(all_docs)
    cosine_sim = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()
    return cosine_sim

# Streamlit UI
def main():
    st.title("📄 AI-Powered Resume Screening Tool")

    # Upload Job Description
    st.subheader("Upload Job Description")
    job_desc_file = st.file_uploader("Upload Job Description (PDF)", type=["pdf"])

    # Upload multiple resumes
    st.subheader("Upload Resumes")
    resume_files = st.file_uploader("Upload Candidate Resumes (PDF)", type=["pdf"], accept_multiple_files=True)

    if st.button("Process") and job_desc_file and resume_files:
        job_desc_text = extract_text_from_pdf(job_desc_file)
        job_desc_text = clean_text(job_desc_text)
        job_desc_text = process_resume(job_desc_text)

        resume_texts = []
        resume_names = []

        for resume_file in resume_files:
            text = extract_text_from_pdf(resume_file)
            text = clean_text(text)
            text = process_resume(text)
            resume_texts.append(text)
            resume_names.append(resume_file.name)

        scores = rank_resumes(job_desc_text, resume_texts)

        results_df = pd.DataFrame({"Resume": resume_names, "Score": scores})
        results_df = results_df.sort_values(by="Score", ascending=False).reset_index(drop=True)

        st.subheader("📊 Ranked Candidates")
        st.dataframe(results_df)

        # Download option
        csv = results_df.to_csv(index=False).encode("utf-8")
        st.download_button("📥 Download Results as CSV", data=csv, file_name="ranked_resumes.csv", mime="text/csv")

if __name__ == "__main__":
    main()
