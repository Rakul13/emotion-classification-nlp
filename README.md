# Emotion Classification Using Natural Language Processing

A comparative NLP project evaluating traditional machine-learning, deep-learning, and transformer-based approaches for classifying short English texts into six emotions.

## Project Overview

This project classifies text into the following emotion categories:

- Sadness
- Joy
- Love
- Anger
- Fear
- Surprise

Five approaches are evaluated:

1. Majority-class baseline
2. Multinomial Naive Bayes with TF-IDF
3. Linear Support Vector Machine with TF-IDF
4. Bidirectional Long Short-Term Memory network
5. Fine-tuned DistilBERT transformer

The workflow includes data validation, exploratory data analysis, text preprocessing, model development, hyperparameter tuning, evaluation, and error analysis.

## Objectives

- Explore the distribution and characteristics of the emotion dataset.
- Prepare text data for traditional and deep-learning models.
- Compare traditional machine-learning models with neural-network and transformer approaches.
- Evaluate performance using accuracy, macro F1, and weighted F1.
- Identify common classification errors and limitations.

## Dataset

The project uses the public DAIR.AI Emotion dataset available through Hugging Face.

The dataset contains 20,000 labelled text samples divided into:

- Training set: 16,000 samples
- Validation set: 2,000 samples
- Test set: 2,000 samples

The class distribution is imbalanced, so macro F1 is used as the main evaluation metric because it gives equal importance to each emotion category.

## Methodology

The analysis follows these stages:

1. Loading and validating the predefined dataset splits.
2. Exploring class balance and text-length distributions.
3. Cleaning text using conservative preprocessing.
4. Creating a majority-class baseline.
5. Training and tuning Naive Bayes and Linear SVM models using TF-IDF features.
6. Training a BiLSTM model with early stopping and dropout.
7. Fine-tuning DistilBERT for six-class emotion classification.
8. Comparing models on the held-out test set.
9. Reviewing confusion matrices and misclassified examples.

## Model Performance

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| DistilBERT | 0.9230 | 0.8825 | 0.9236 |
| BiLSTM | 0.8980 | 0.8442 | 0.8978 |
| Linear SVM | 0.8905 | 0.8372 | 0.8895 |
| Multinomial Naive Bayes | 0.8040 | 0.6906 | 0.7884 |
| Majority-class baseline | 0.3475 | 0.0860 | 0.1792 |

DistilBERT achieved the strongest overall performance. Linear SVM also produced competitive results while requiring substantially fewer computational resources than the deep-learning models.

## Key Findings

- DistilBERT achieved the highest accuracy and macro F1 score.
- BiLSTM slightly outperformed Linear SVM, showing the value of sequential context.
- Linear SVM provided a strong and computationally efficient traditional baseline.
- Naive Bayes performed better than the majority-class baseline but struggled with minority emotions.
- Common errors occurred between semantically related emotions, particularly sadness and fear, and joy and love.

## Technologies Used

- Python
- pandas
- NumPy
- Matplotlib
- Seaborn
- scikit-learn
- TensorFlow and Keras
- PyTorch
- Hugging Face Datasets
- Hugging Face Transformers
- Jupyter Notebook


