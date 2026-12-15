import torch
import re
import pdfplumber
from transformers import DistilBertTokenizerFast, DistilBertModel
from sklearn.metrics.pairwise import cosine_similarity


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)  # remove punctuation
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


tokenizer = DistilBertTokenizerFast.from_pretrained("saved_model")
model = DistilBertModel.from_pretrained("saved_model")
def get_embedding(text):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=512
    )

    with torch.no_grad():
        outputs = model(**inputs)

    # Mean pooling
    embedding = outputs.last_hidden_state.mean(dim=1)
    return embedding
from sklearn.metrics.pairwise import cosine_similarity

def calculate_similarity(resume_text, jd_text):
    resume_embedding = get_embedding(resume_text)
    jd_embedding = get_embedding(jd_text)

    similarity = cosine_similarity(
        resume_embedding.numpy(),
        jd_embedding.numpy()
    )[0][0]

    return round(similarity * 100, 2)

# -----------------------------
# SMART SKILL DICTIONARY
# -----------------------------

skills_dict = {
    "python": ["python"],
    "java": ["java"],
    "c++": ["c++"],
    "sql": ["sql", "mysql", "postgres", "database"],
    "machine learning": ["machine learning", "ml"],
    "deep learning": ["deep learning", "dl"],
    "nlp": ["nlp", "natural language processing"],
    "tensorflow": ["tensorflow"],
    "pytorch": ["pytorch"],
    "aws": ["aws", "amazon web services"],
    "docker": ["docker"],
    "kubernetes": ["kubernetes"],
    "power bi": ["power bi"],
    "tableau": ["tableau"],
    "excel": ["excel"],
    "data analysis": ["data analysis", "data analytics"],
    "communication": ["communication"],
    "leadership": ["leadership"],
    "project management": ["project management"]
}

# -----------------------------
# IMPROVED SKILL EXTRACTION
# -----------------------------
def extract_skills(text):
    text = clean_text(text)
    found_skills = []

    for main_skill, variations in skills_dict.items():
        for v in variations:
            if f" {v} " in f" {text} ":
                found_skills.append(main_skill)
                break

    return found_skills