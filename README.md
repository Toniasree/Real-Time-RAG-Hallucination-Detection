# Real-Time Hallucination Detection in RAG Systems Using 1D-CNN Classifiers and Explainable AI

A Retrieval-Augmented Generation (RAG) application that retrieves relevant document information, generates answers using FLAN-T5, and estimates hallucination risk using a DistilBERT + 1D-CNN classifier.

## Project Overview

This project integrates Retrieval-Augmented Generation (RAG), deep learning-based hallucination classification, and Explainable AI (XAI) to analyze generated answers.

The application allows users to:
- Ask questions using a predefined knowledge base.
- Upload PDF and TXT documents.
- Retrieve relevant document chunks using semantic similarity.
- Generate answers using FLAN-T5.
- Estimate hallucination risk using a trained DistilBERT + 1D-CNN classifier.
- View SHAP-based explanations for selected classifier examples.
- Reject unsupported questions when retrieval similarity is below a configurable threshold.

## System Architecture

1. **Document Processing:** Documents are split into overlapping sentence-based chunks.
2. **Embedding Generation:** Sentence Transformers (`all-MiniLM-L6-v2`) converts chunks into dense vector representations.
3. **Vector Retrieval:** FAISS performs similarity-based document retrieval.
4. **Answer Generation:** FLAN-T5-small generates answers using retrieved context.
5. **Hallucination Classification:** DistilBERT embeddings are processed by a trained 1D-CNN classifier.
6. **Explainable AI:** SHAP GradientExplainer provides embedding-position-level explanations for selected test examples.
7. **User Interface:** Streamlit provides an interactive application.

## Technologies Used

- Python
- PyTorch
- Transformers
- Sentence Transformers
- FAISS
- Scikit-learn
- SHAP
- Streamlit
- Pandas and NumPy
- PyArrow
- pypdf

## Dataset

The hallucination classification experiments use the HaluEval dataset.

- Training samples: 8,000
- Testing samples: 2,000
- Classes: Non-hallucinated and hallucinated answers

The dataset is used for classifier training and evaluation. The runtime RAG application uses its own knowledge-base documents.

## Experimental Results

### DistilBERT + 1D-CNN

| Metric | Test Result |
|---|---:|
| Accuracy | 85.30% |
| Precision | 80.41% |
| Recall | 93.41% |
| F1-score | 86.43% |

Confusion matrix:

```text
                 Predicted
                 0      1
Actual 0        770    228
Actual 1         66    936
```

### Baseline Models

| Model | F1-score |
|---|---:|
| Logistic Regression | 97.09% |
| Random Forest | 97.18% |
| Numerical 1D-CNN | 97.19% |

The baseline results are affected by answer-length bias in the dataset. Length-matched evaluation was also conducted to investigate this issue.

## Explainable AI

SHAP GradientExplainer was integrated with the DistilBERT + 1D-CNN classifier.

- Background samples: 4 training embeddings
- SHAP samples: 20
- Explained output: Hallucination probability (class 1)
- Selected test examples: One example from each class

The current explanations represent token-position-level importance aggregated over embedding dimensions. They are not word-level explanations and are not generated for the entire test dataset.

## Application Features

- Interactive Streamlit dashboard
- PDF and TXT document upload
- Semantic document retrieval
- FLAN-T5 answer generation
- DistilBERT + 1D-CNN hallucination-risk estimation
- Unsupported-question handling
- SHAP visualization

## Project Structure

```text
HaluEval_Hallucination_Detection/
│
├── app/          # Streamlit application
├── data/         # Dataset and sample data
├── features/     # Extracted numerical features and labels
├── models/       # Trained models
├── notebooks/    # Experiment notebooks
├── reports/      # Experimental and testing reports
├── results/      # Evaluation results and visualizations
├── src/          # Training, testing and implementation scripts
├── .gitignore
└── README.md
```

Large DistilBERT embedding files and the Python virtual environment are excluded from this GitHub repository.

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/Toniasree/Real-Time-RAG-Hallucination-Detection.git
cd HaluEval_Hallucination_Detection
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

Install the required packages used by the project, including:

```bash
pip install streamlit torch transformers sentence-transformers faiss-cpu scikit-learn pandas numpy pyarrow shap pypdf matplotlib joblib
```

### 5. Run the application

```bash
streamlit run app/app.py
```

The application will open in your browser.

**Note:** The trained model files and required runtime assets must be available in their expected project directories. Large embedding files excluded from GitHub may need to be regenerated if a particular script requires them.

## Limitations

- The classifier estimates hallucination risk; it does not guarantee factual correctness.
- False positives and false negatives are possible.
- HaluEval is a benchmark dataset and may not represent every real-world RAG application.
- The short-answer subset showed weaker classification performance.
- The RAG demonstration knowledge base is relatively small.
- The retrieval similarity threshold is provisional and requires further calibration.
- SHAP explanations currently cover two selected examples and are embedding-position-level explanations.

## Future Enhancements

- Evaluate on larger real-world RAG datasets.
- Improve short-answer classification.
- Calibrate retrieval and classification thresholds.
- Add broader SHAP explanations and more evaluation examples.
- Optimize model inference and application performance.

## Author

**D Tonia Sree**

Integrated M.Tech – Computer Science and Engineering (Data Science)

Vellore Institute of Technology (VIT)

---

*Academic project focused on Retrieval-Augmented Generation, hallucination detection, deep learning, and Explainable AI.*

---

## 📸 Application Screenshots

### 1. Main Dashboard
![Main Dashboard](results/screenshots/01_main_dashboard.png)

### 2. RAG Pipeline
![RAG Pipeline](results/screenshots/02_rag_pipeline.png)

### 3. Hallucination Detection
![Hallucination Detection](results/screenshots/03_hallucination_detection.png)

### 4. SHAP Analysis
![SHAP Analysis](results/screenshots/04_shap_analysis.png)

### 5. Interpretation
![Interpretation](results/screenshots/05_interpretation.png)
