import os
import re
import pandas as pd
from PyPDF2 import PdfReader   # ✅ NEW
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------- Text cleaning ----------
def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z0-9+\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ---------- Read TXT ----------
def read_txt_file(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

# ---------- Read PDF ----------
def read_pdf_file(path: str) -> str:
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text

# ---------- Skill List ----------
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

def normalize_skill(s: str) -> str:
    return {
        "sklearn": "scikit-learn",
        "github": "git",
    }.get(s, s)

def extract_skills(text: str) -> set:
    t = " " + clean_text(text) + " "
    found = set()

    for skill in SKILL_LIST:
        pattern = r"(?<![a-z0-9])" + re.escape(skill) + r"(?![a-z0-9])"
        if re.search(pattern, t):
            found.add(normalize_skill(skill))

    return found

# ---------- Main ranking ----------
def rank_resumes(job_description: str, resumes_folder: str) -> pd.DataFrame:
    
    # ✅ Read both TXT + PDF
    resume_files = [
        f for f in os.listdir(resumes_folder)
        if f.lower().endswith(".txt") or f.lower().endswith(".pdf")
    ]

    if not resume_files:
        raise FileNotFoundError("No resume files found!")

    resumes = []

    for file in resume_files:
        path = os.path.join(resumes_folder, file)

        # ✅ Handle file types
        if file.lower().endswith(".pdf"):
            raw = read_pdf_file(path)
        else:
            raw = read_txt_file(path)

        resumes.append((file, raw, clean_text(raw)))

    # ---------- Prepare JD ----------
    jd_raw = job_description
    jd_clean = clean_text(job_description)

    # ---------- TF-IDF ----------
    corpus = [jd_clean] + [r[2] for r in resumes]
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(corpus)

    jd_vector = tfidf_matrix[0]
    resume_vectors = tfidf_matrix[1:]

    scores = cosine_similarity(resume_vectors, jd_vector).flatten()

    # ---------- Skill Extraction ----------
    jd_skills = extract_skills(jd_raw)

    rows = []

    for i, (fname, raw_text, _) in enumerate(resumes):
        r_skills = extract_skills(raw_text)

        matched = sorted(list(r_skills.intersection(jd_skills)))
        missing = sorted(list(jd_skills.difference(r_skills)))

        rows.append({
            "Resume": fname,
            "Match_Score": float(scores[i]),
            "Match_%": round(scores[i] * 100, 2),
            "Matched_Skills": ", ".join(matched) if matched else "-",
            "Missing_Skills": ", ".join(missing) if missing else "-"
        })

    result = pd.DataFrame(rows).sort_values(by="Match_%", ascending=False).reset_index(drop=True)
    result.insert(0, "Rank", result.index + 1)

    return result

# ---------- Run ----------
if __name__ == "__main__":
    job_description = """
    We are hiring a Machine Learning Intern with skills in Python, NLP, pandas, numpy,
    scikit-learn, data preprocessing, text classification, TF-IDF, and cosine similarity.
    Knowledge of Git is a plus.
    """

    resumes_folder = "resumes"

    ranked = rank_resumes(job_description, resumes_folder)

    print("\n=== Resume Ranking Results (with Skill Match) ===\n")
    print(ranked.to_string(index=False))

    ranked.to_csv("resume_results_with_skills.csv", index=False)
    print("\nSaved file: resume_results_with_skills.csv")