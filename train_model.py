# ==============================
# AI RESUME CLASSIFICATION TRAINING SCRIPT
# ==============================

import os
import re
import pdfplumber
import pandas as pd
import torch

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    Trainer,
    TrainingArguments
)
from datasets import Dataset
import joblib


# ==============================
# 1️⃣ CONFIGURATION
# ==============================

# Folder containing categorized resume PDFs
DATA_PATH = "C:/Users/himas/AI Reume Screening/data/data"

# Save processed CSV to avoid reading PDFs every time
PROCESSED_FILE = "processed_resumes.csv"


# ==============================
# 2️⃣ TEXT CLEANING FUNCTION
# ==============================

def clean_text(text):
    """
    Basic cleaning:
    - Convert to lowercase
    - Remove extra spaces
    """
    text = str(text).lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# ==============================
# 3️⃣ LOAD OR BUILD DATASET
# ==============================

if os.path.exists(PROCESSED_FILE):
    print("Loading existing processed dataset...")
    df = pd.read_csv(PROCESSED_FILE)
else:
    print("Reading PDFs and extracting text...")

    texts = []
    labels = []

    # Loop through each category folder
    for category in os.listdir(DATA_PATH):
        category_path = os.path.join(DATA_PATH, category)

        if os.path.isdir(category_path):
            for file in os.listdir(category_path):
                if file.endswith(".pdf"):

                    file_path = os.path.join(category_path, file)

                    try:
                        # Extract text from PDF
                        with pdfplumber.open(file_path) as pdf:
                            text = ""
                            for page in pdf.pages:
                                text += page.extract_text() or ""

                        texts.append(text)
                        labels.append(category)

                    except:
                        print("Error reading:", file_path)

    # Create DataFrame
    df = pd.DataFrame({
        "resume_text": texts,
        "category": labels
    })

    # Save for future runs
    df.to_csv(PROCESSED_FILE, index=False)
    print("Dataset saved.")


# ==============================
# 4️⃣ CLEAN DATA
# ==============================

df["clean_text"] = df["resume_text"].apply(clean_text)

# Remove very short resumes (noise reduction)
df = df[df["clean_text"].str.len() > 500]

print("Total resumes used:", len(df))


# ==============================
# 5️⃣ LABEL ENCODING
# ==============================

# Convert category names into numeric labels
label_encoder = LabelEncoder()
df["label"] = label_encoder.fit_transform(df["category"])

num_labels = len(label_encoder.classes_)


# ==============================
# 6️⃣ TRAIN-TEST SPLIT
# ==============================

train_texts, test_texts, train_labels, test_labels = train_test_split(
    df["clean_text"].tolist(),
    df["label"].tolist(),
    test_size=0.2,
    random_state=42,
    stratify=df["label"]  # Keeps class balance
)


# ==============================
# 7️⃣ TOKENIZATION
# ==============================

# Load DistilBERT tokenizer
tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

def tokenize(batch):
    """
    Convert text into BERT input format:
    - Token IDs
    - Attention mask
    """
    return tokenizer(
        batch["text"],
        padding="max_length",
        truncation=True,
        max_length=128  # Reduced for CPU efficiency
    )

# Convert to HuggingFace dataset
train_dataset = Dataset.from_dict({"text": train_texts, "label": train_labels})
test_dataset = Dataset.from_dict({"text": test_texts, "label": test_labels})

# Apply tokenization
train_dataset = train_dataset.map(tokenize, batched=True)
test_dataset = test_dataset.map(tokenize, batched=True)

# Set dataset format for PyTorch
train_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])
test_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])


# ==============================
# 8️⃣ LOAD DISTILBERT MODEL
# ==============================

model = DistilBertForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=num_labels
)


# ==============================
# 9️⃣ TRAINING CONFIGURATION
# ==============================

training_args = TrainingArguments(
    output_dir="./results",
    per_device_train_batch_size=4,   # Small batch for CPU
    per_device_eval_batch_size=4,
    num_train_epochs=1,              # Increase to 2 if stable
    logging_dir="./logs"
)


# ==============================
# 🔟 TRAIN MODEL
# ==============================

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset
)

print("Training model...")
trainer.train()

print("Evaluating model...")
results = trainer.evaluate()
print("Model evaluation loss:", results["eval_loss"])


# ==============================
# 11️⃣ SAVE MODEL
# ==============================

# Save trained model & tokenizer
model.save_pretrained("saved_model")
tokenizer.save_pretrained("saved_model")

# Save label encoder
joblib.dump(label_encoder, "saved_model/label_encoder.pkl")

print("Model saved successfully.")