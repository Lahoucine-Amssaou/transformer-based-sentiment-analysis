
# Transformer-Based Sentiment Analysis

## Overview

This project explores binary sentiment classification using Natural Language Processing (NLP) techniques.

It compares a traditional Machine Learning approach based on TF-IDF and Logistic Regression with a fine-tuned Transformer model, DistilBERT, using the Stanford Sentiment Treebank (SST-2) dataset.

The objective is to evaluate the benefits of contextual language representations for sentiment analysis.

## Models

### 1. TF-IDF + Logistic Regression
A traditional Machine Learning baseline using TF-IDF to convert text into numerical features, followed by a Logistic Regression classifier.

### 2. DistilBERT
A pretrained Transformer model fine-tuned for binary sentiment classification.

- Pretrained model: `distilbert-base-uncased`
- Dataset: SST-2
- Maximum sequence length: 67
- Learning rate: 2e-5
- Training epochs: 1

## Results

| Model | Accuracy | F1-score |
|---|---:|---:|
| TF-IDF + Logistic Regression | 79.01% | 80.68% |
| DistilBERT | **90.60%** | **90.89%** |


### Performance Visualization

**Confusion Matrix – DistilBERT**

![DistilBERT Confusion Matrix](results/confusion_matrix.png)

**Model Comparison – TF-IDF vs DistilBERT**

![Model Comparison](results/model_comparison.png)


DistilBERT achieved an improvement of 11.58 percentage points in Accuracy and 10.21 percentage points in F1-score compared with the baseline.

## Project Structure

```text
transformer-based-sentiment-analysis/
│
├── README.md
├── sentiment_analysis.ipynb
├── requirements.txt
└── results/
    ├── confusion_matrix.png
    └── model_comparison.png
```

## Technologies

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- Scikit-learn
- Pandas
- NumPy
- Matplotlib

## Dataset

The project uses the [Stanford Sentiment Treebank (SST-2)](https://huggingface.co/datasets/stanfordnlp/sst2) dataset, available through Hugging Face.

## Key Takeaways

- Implemented a traditional NLP baseline using TF-IDF and Logistic Regression.
- Fine-tuned a pretrained DistilBERT model for sentiment classification.
- Evaluated both approaches using Accuracy and F1-score.
- Analyzed misclassified examples to identify model limitations.

