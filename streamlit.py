import re
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from PyPDF2 import PdfReader   # ✅ NEW

SKILL_LIST = [
    "python", "java", "c", "c++", "sql", "mysql", "mongodb",
    "machine learning", "deep learning", "nlp",
    "pandas", "numpy", "scikit-learn", "sklearn",
    "tensorflow", "pytorch", "keras",
    "data analysis", "data preprocessing", "feature engineering",
    "tf-idf", "cosine similarity",
    "classification", "regression",
    "flask", "django", "streamlit",
    "git", "github", "linux",
    "power bi", "tableau", "excel"
]

# ---------- CLEAN TEXT ----------
def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z0-9+\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ---------- PDF READER ----------
def read_pdf(file):
    reader = PdfReader(file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text

# ---------- SKILL NORMALIZATION ----------
def normalize_skill(s: str) -> str:
    return {"sklearn": "scikit-learn", "github": "git"}.get(s, s)

# ---------- SKILL EXTRACTION ----------
def extract_skills(text: str) -> set:
    t = " " + clean_text(text) + " "
    found = set()
    for skill in SKILL_LIST:
        pattern = r"(?<![a-z0-9])" + re.escape(skill) + r"(?![a-z0-9])"
        if re.search(pattern, t):
            found.add(normalize_skill(skill))
    return found

# ---------- UI ----------
st.set_page_config(page_title="Resume Ranking System (NLP)", layout="wide")

st.title("📄 Resume Ranking System (NLP)")
st.write("Ranks resumes using **TF-IDF + Cosine Similarity** and shows **Matched & Missing Skills**.")

jd = st.text_area("✅ Paste Job Description here", height=180)

# ✅ UPDATED uploader (PDF + TXT)
uploaded = st.file_uploader(
    "📌 Upload Resume Files (PDF or TXT)",
    type=["pdf", "txt"],
    accept_multiple_files=True
)

if st.button("🚀 Rank Resumes"):
    if not jd.strip():
        st.error("Please paste a Job Description.")
        st.stop()

    if not uploaded:
        st.error("Please upload at least one resume file.")
        st.stop()

    jd_clean = clean_text(jd)
    jd_skills = extract_skills(jd)

    resumes = []

    # ✅ HANDLE PDF + TXT
    for f in uploaded:
        if f.type == "application/pdf":
            raw = read_pdf(f)
        else:
            raw = f.read().decode("utf-8", errors="ignore")

        resumes.append((f.name, raw, clean_text(raw)))

    # ---------- TF-IDF ----------
    corpus = [jd_clean] + [r[2] for r in resumes]
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf = vectorizer.fit_transform(corpus)

    scores = cosine_similarity(tfidf[1:], tfidf[0]).flatten()

    # ---------- RESULTS ----------
    rows = []
    for i, (name, raw, _) in enumerate(resumes):
        r_skills = extract_skills(raw)
        matched = sorted(list(r_skills.intersection(jd_skills)))
        missing = sorted(list(jd_skills.difference(r_skills)))

        rows.append({
            "Resume": name,
            "Match_%": round(scores[i] * 100, 2),
            "Matched_Skills": ", ".join(matched) if matched else "-",
            "Missing_Skills": ", ".join(missing) if missing else "-"
        })

    df = pd.DataFrame(rows).sort_values("Match_%", ascending=False).reset_index(drop=True)
    df.insert(0, "Rank", df.index + 1)

    # ---------- OUTPUT ----------
    st.success("✅ Ranking completed!")
    st.dataframe(df, use_container_width=True)

    # CSV download
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download Results CSV", data=csv, file_name="resume_results.csv", mime="text/csv")