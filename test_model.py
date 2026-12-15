from transformers import DistilBertForSequenceClassification, DistilBertTokenizerFast
import torch

# Load model
model = DistilBertForSequenceClassification.from_pretrained("saved_model")
tokenizer = DistilBertTokenizerFast.from_pretrained("saved_model")

text = "Experienced Python developer with machine learning and SQL knowledge."

inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)

with torch.no_grad():
    outputs = model(**inputs)

prediction = torch.argmax(outputs.logits, dim=1)

print("Prediction index:", prediction.item())