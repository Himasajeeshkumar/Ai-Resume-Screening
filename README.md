# AI Resume Screening System

## Project Overview
The AI Resume Screening System is a machine learning-based application designed to automate the process of screening resumes for job recruitment. The system analyzes resumes, extracts relevant information, and evaluates how well a candidate matches the job requirements.

This project helps recruiters quickly shortlist candidates by combining semantic similarity analysis and skill matching using Natural Language Processing (NLP) and transformer-based models.

---

## Problem Statement
Recruiters often receive hundreds or thousands of resumes for a single job position. Manually reviewing each resume is time-consuming and inconsistent. This project aims to automate the resume screening process by using AI to rank and shortlist candidates based on job requirements.

---

## Objectives
- Automate resume screening using AI
- Extract relevant information from resumes
- Match resumes with job descriptions
- Rank candidates based on similarity and skill overlap
- Provide an easy-to-use interface for resume evaluation

---

## Dataset
The dataset contains **2484 resumes across 24 different job categories**. Each category includes resumes related to specific professions such as:

- Information Technology
- Engineering
- Finance
- Healthcare
- Sales
- HR
- Banking
- Agriculture
- Consulting
- and more.

Each resume is stored in PDF format and categorized by job domain.

---

## Technologies Used
The project uses the following technologies:

- Python
- Natural Language Processing (NLP)
- DistilBERT Transformer Model
- PyTorch
- Scikit-learn
- Streamlit (for user interface)
- PDF processing libraries

---

## Project Workflow

### 1. Data Loading
Resumes are loaded from categorized folders containing PDF files.

### 2. Text Extraction
Text is extracted from PDF resumes using PDF processing tools.

### 3. Text Preprocessing
The text is cleaned by:
- Converting to lowercase
- Removing special characters
- Removing extra spaces

### 4. Model Training
A **DistilBERT transformer model** is fine-tuned to classify resumes into their respective job categories.

### 5. Semantic Similarity
The system calculates similarity between the resume and job description using embeddings and cosine similarity.

### 6. Skill Matching
The system identifies important skills from the resume and compares them with job-required skills.

### 7. Final Scoring
A final score is calculated based on:
- Semantic similarity
- Skill match percentage

### 8. Shortlisting Decision
If the score crosses a threshold value, the candidate is shortlisted.

---

## Model Performance
- Model Used: DistilBERT
- Classification Accuracy: **~75%**

The model successfully learns resume patterns and job domain features.

---

## Project Structure
# AI Resume Screening System

## Project Overview
The AI Resume Screening System is a machine learning-based application designed to automate the process of screening resumes for job recruitment. The system analyzes resumes, extracts relevant information, and evaluates how well a candidate matches the job requirements.

This project helps recruiters quickly shortlist candidates by combining semantic similarity analysis and skill matching using Natural Language Processing (NLP) and transformer-based models.

---

## Problem Statement
Recruiters often receive hundreds or thousands of resumes for a single job position. Manually reviewing each resume is time-consuming and inconsistent. This project aims to automate the resume screening process by using AI to rank and shortlist candidates based on job requirements.

---

## Objectives
- Automate resume screening using AI
- Extract relevant information from resumes
- Match resumes with job descriptions
- Rank candidates based on similarity and skill overlap
- Provide an easy-to-use interface for resume evaluation

---

## Dataset
The dataset contains **2484 resumes across 24 different job categories**. Each category includes resumes related to specific professions such as:

- Information Technology
- Engineering
- Finance
- Healthcare
- Sales
- HR
- Banking
- Agriculture
- Consulting
- and more.

Each resume is stored in PDF format and categorized by job domain.

---

## Technologies Used
The project uses the following technologies:

- Python
- Natural Language Processing (NLP)
- DistilBERT Transformer Model
- PyTorch
- Scikit-learn
- Streamlit (for user interface)
- PDF processing libraries

---

## Project Workflow

### 1. Data Loading
Resumes are loaded from categorized folders containing PDF files.

### 2. Text Extraction
Text is extracted from PDF resumes using PDF processing tools.

### 3. Text Preprocessing
The text is cleaned by:
- Converting to lowercase
- Removing special characters
- Removing extra spaces

### 4. Model Training
A **DistilBERT transformer model** is fine-tuned to classify resumes into their respective job categories.

### 5. Semantic Similarity
The system calculates similarity between the resume and job description using embeddings and cosine similarity.

### 6. Skill Matching
The system identifies important skills from the resume and compares them with job-required skills.

### 7. Final Scoring
A final score is calculated based on:
- Semantic similarity
- Skill match percentage

### 8. Shortlisting Decision
If the score crosses a threshold value, the candidate is shortlisted.

---

## Model Performance
- Model Used: DistilBERT
- Classification Accuracy: **~75%**

The model successfully learns resume patterns and job domain features.

---

## Project Structure
# AI Resume Screening System

## Project Overview
The AI Resume Screening System is a machine learning-based application designed to automate the process of screening resumes for job recruitment. The system analyzes resumes, extracts relevant information, and evaluates how well a candidate matches the job requirements.

This project helps recruiters quickly shortlist candidates by combining semantic similarity analysis and skill matching using Natural Language Processing (NLP) and transformer-based models.

---

## Problem Statement
Recruiters often receive hundreds or thousands of resumes for a single job position. Manually reviewing each resume is time-consuming and inconsistent. This project aims to automate the resume screening process by using AI to rank and shortlist candidates based on job requirements.

---

## Objectives
- Automate resume screening using AI
- Extract relevant information from resumes
- Match resumes with job descriptions
- Rank candidates based on similarity and skill overlap
- Provide an easy-to-use interface for resume evaluation

---

## Dataset
The dataset contains **2484 resumes across 24 different job categories**. Each category includes resumes related to specific professions such as:

- Information Technology
- Engineering
- Finance
- Healthcare
- Sales
- HR
- Banking
- Agriculture
- Consulting
- and more.

Each resume is stored in PDF format and categorized by job domain.

---

## Technologies Used
The project uses the following technologies:

- Python
- Natural Language Processing (NLP)
- DistilBERT Transformer Model
- PyTorch
- Scikit-learn
- Streamlit (for user interface)
- PDF processing libraries

---

## Project Workflow

### 1. Data Loading
Resumes are loaded from categorized folders containing PDF files.

### 2. Text Extraction
Text is extracted from PDF resumes using PDF processing tools.

### 3. Text Preprocessing
The text is cleaned by:
- Converting to lowercase
- Removing special characters
- Removing extra spaces

### 4. Model Training
A **DistilBERT transformer model** is fine-tuned to classify resumes into their respective job categories.

### 5. Semantic Similarity
The system calculates similarity between the resume and job description using embeddings and cosine similarity.

### 6. Skill Matching
The system identifies important skills from the resume and compares them with job-required skills.

### 7. Final Scoring
A final score is calculated based on:
- Semantic similarity
- Skill match percentage

### 8. Shortlisting Decision
If the score crosses a threshold value, the candidate is shortlisted.

---

## Model Performance
- Model Used: DistilBERT
- Classification Accuracy: **~75%**

The model successfully learns resume patterns and job domain features.

---

## Project Structure
AI_Resume_Screening/
│
├── data/
│ ├── ACCOUNTANT/
│ ├── ADVOCATE/
│ ├── ENGINEERING/
│ └── ...
│
├── train_model.py
├── app.py
├── utils.py
├── requirements.txt
│
├── AI_Resume_Screening_Presentation.pptx
├── AI_Resume_Screening_Documentation.pdf
└── README.md

---

## How to Run the Project

### Step 1: Install Dependencies

### Step 2: Train the Model

### Step 3: Run the Application

---

## Application Features

- Upload resume in PDF format
- Predict resume category
- Compare resume with job description
- Calculate similarity score
- Identify matching skills
- Show final candidate score
- Provide shortlist decision

---

## Future Improvements
- Improve classification accuracy with larger datasets
- Add named entity recognition for skill extraction
- Support multiple job descriptions
- Deploy the system as a web application
- Integrate with recruitment platforms

---

## Conclusion
The AI Resume Screening System demonstrates how Natural Language Processing and transformer models can assist recruiters in efficiently analyzing resumes. The system reduces manual effort and improves consistency in candidate selection.

---

## Author
Hima Sajeesh Kumar  
B.Tech CSE (AI & ML)