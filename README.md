# 🚨 NLP Disaster Tweets Classification

An end-to-end **Natural Language Processing (NLP)** project for classifying tweets as **Disaster** or **Non-Disaster** using traditional Machine Learning, Deep Learning, Word Embeddings, and Transformer-based models.

The project explores multiple NLP techniques including **text preprocessing, stemming, CountVectorizer, TF-IDF, GloVe embeddings, Naive Bayes, XGBoost, Logistic Regression, LSTM, GloVe-LSTM, and DistilBERT**.

---

## 📌 Project Information

* **Project Type:** NLP Task
* **Batch:** Data Science MITM
* **Dataset:** Natural Language Processing with Disaster Tweets
* **Number of Tweets:** 7,613
* **Problem Type:** Binary Text Classification
* **Target Classes:**

  * `0` → Non-Disaster Tweet
  * `1` → Disaster Tweet

---

## 🎯 Project Objective

The objective of this project is to build an NLP-based classification system capable of determining whether a tweet refers to a **real disaster** or is simply a **non-disaster/general tweet**.

The project compares traditional NLP approaches with deep learning and transformer-based models to determine which technique provides the best classification performance.

---

## 📂 Dataset

The dataset contains **7,613 tweets** and the following 5 columns:

| Column     | Description                        |
| ---------- | ---------------------------------- |
| `id`       | Unique ID of the tweet             |
| `keyword`  | Disaster-related keyword           |
| `location` | Location associated with the tweet |
| `text`     | Actual tweet content               |
| `target`   | Classification label               |

### Target Distribution

| Class              | Tweets | Percentage |
| ------------------ | -----: | ---------: |
| Non-Disaster (`0`) |  4,342 |     57.03% |
| Disaster (`1`)     |  3,271 |     42.97% |

### Missing Values

* `id`: 0
* `keyword`: 61
* `location`: 2,533
* `text`: 0
* `target`: 0

There were **no duplicate rows** in the dataset.

---

# 📝 Project Tasks

## 💎 Task 1 — Loading Data

The Disaster Tweets dataset was loaded and inspected using Pandas.

The following initial checks were performed:

* Dataset dimensions
* Column names
* Data types
* Missing values
* Duplicate records
* First few observations

### Dataset Shape

```text
(7613, 5)
```

---

## 📊 Task 2 — Exploratory Data Analysis

Exploratory Data Analysis was performed to understand the characteristics of the tweets.

The analysis included:

* Target class distribution
* Tweet length analysis
* Word count analysis
* Missing-value analysis
* Keyword analysis
* Location analysis
* Disaster vs Non-Disaster comparison

### Class Distribution

```text
Non-Disaster : 4342 (57.03%)
Disaster     : 3271 (42.97%)
```

The dataset is reasonably balanced between the two classes.

---

## ⚙️ Task 3 — Data Preprocessing

A complete NLP preprocessing pipeline was developed.

### 3.1 Cleaning the Corpus

The following cleaning operations were applied:

* Conversion to lowercase
* URL removal
* HTML tag removal
* Twitter mention removal
* Hashtag-symbol removal
* Number removal
* Punctuation removal
* Special-character removal
* Extra-space removal
* Stopword removal

### 3.2 Stemming

**Porter Stemmer** from NLTK was used to convert words into their stem/root forms.

Examples:

```text
running    → run
playing    → play
flooding   → flood
destroyed  → destroy
disasters  → disast
```

### 3.3 Complete Preprocessing Pipeline

All cleaning and stemming operations were combined into a single preprocessing pipeline and applied to all **7,613 tweets**.

Example:

```text
Original:
Our Deeds are the Reason of this #earthquake May ALLAH Forgive us all

Processed:
deed reason earthquak may allah forgiv us
```

### 3.4 Target Encoding

The target variable was encoded as:

```text
0 → Non-Disaster
1 → Disaster
```

---

## 📊 Task 4 — Token Visualization

The processed tweets were tokenized and analyzed.

### Token Statistics

```text
Total Tokens  : 66,542
Unique Tokens : 10,915
```

### Most Frequent Token

```text
like → 411 occurrences
```

### Frequent Disaster Words

Some of the most frequent words in disaster tweets were:

```text
fire
bomb
kill
news
flood
disast
california
crash
suicid
polic
train
```

### Frequent Non-Disaster Words

Common words in non-disaster tweets included:

```text
like
get
amp
new
go
one
love
bodi
bag
time
day
video
want
```

WordClouds and frequency plots were generated to visualize commonly occurring tokens.

---

# 🔢 Task 5 — Vectorization

Multiple vectorization techniques were implemented.

## 5.1 CountVectorizer

CountVectorizer was tested using multiple configurations.

The final configuration used:

```text
max_features = 5000
ngram_range  = (1, 2)
min_df       = 2
```

Final matrix:

```text
CountVectorizer Matrix Shape: (7613, 5000)
```

---

## 5.2 TF-IDF

TF-IDF was used to assign weights to words based on their importance within the tweet collection.

```text
TF-IDF Matrix Shape : (7613, 5000)
Vocabulary Size     : 5000
```

---

## 5.3 GloVe Word Embeddings

Pretrained **GloVe 6B 100-dimensional word embeddings** were used.

```text
GloVe Vectors Loaded : 400,000
Embedding Dimension  : 100

GloVe Tweet Matrix:
(7613, 100)
```

### GloVe Vocabulary Coverage

```text
Unique Dataset Words : 10,915
Words Found in GloVe : 7,157
Coverage              : 65.57%
```

---

# 🤖 Task 6 — Machine Learning Modeling

Three approaches were evaluated.

## 6.1 Naive Bayes — Document Term Matrix

Results:

```text
Accuracy  : 82.40%
Precision : 85.48%
Recall    : 71.10%
F1 Score  : 77.63%
```

---

## 6.2 Naive Bayes — TF-IDF

Results:

```text
Accuracy  : 82.21%
Precision : 88.07%
Recall    : 67.74%
F1 Score  : 76.58%
```

---

## 6.3 XGBoost — GloVe

Results:

```text
Accuracy  : 79.51%
Precision : 78.12%
Recall    : 72.63%
F1 Score  : 75.28%
```

Among the Task 6 models, **Naive Bayes with DTM** achieved the highest accuracy of **82.40%**.

---

# 🧠 Task 7 — LSTM

A Long Short-Term Memory neural network was developed for disaster tweet classification.

### Architecture

```text
Embedding
    ↓
SpatialDropout1D
    ↓
LSTM (64 units)
    ↓
Dense (32, ReLU)
    ↓
Dropout
    ↓
Dense (1, Sigmoid)
```

### LSTM Performance

```text
Accuracy  : 76.49%
Precision : 76.52%
Recall    : 65.29%
F1 Score  : 70.46%
```

---

# 🤗 Task 8 — DistilBERT

A pretrained **DistilBERT** transformer was fine-tuned for disaster tweet classification.

Model:

```text
distilbert-base-uncased
```

Unlike the traditional models, DistilBERT was trained using the original tweet text and its own tokenizer.

### Training Configuration

```text
Train Samples : 6090
Test Samples  : 1523
Epochs        : 2
Learning Rate : 2e-5
Batch Size    : 16
Max Length    : 128
```

### DistilBERT Performance

```text
Accuracy  : 85.10%
Precision : 85.06%
Recall    : 79.20%
F1 Score  : 82.03%
```

### Confusion Matrix

```text
[[778,  91],
 [136, 518]]
```

🏆 **DistilBERT achieved the highest overall project accuracy of 85.10%.**

---

# 🚨 Task 9 — NLP: Disaster Tweets

A complete focused NLP pipeline was implemented for the Disaster Tweets classification problem.

## 9.1 EDA

The analysis included:

* Dataset inspection
* Class distribution
* Missing values
* Tweet length
* Word count
* Disaster vs Non-Disaster comparison

Average tweet lengths:

```text
Non-Disaster : 95.71 characters
Disaster     : 108.11 characters
```

Average word counts:

```text
Non-Disaster : 14.70 words
Disaster     : 15.17 words
```

---

## 9.2 Data Preprocessing

The tweets were cleaned using:

* Lowercasing
* URL removal
* Mention removal
* HTML removal
* Number removal
* Special-character removal
* Stopword removal
* Stemming

---

## 9.3 WordCloud

Separate WordClouds were generated for:

* 🚨 Disaster Tweets
* 💬 Non-Disaster Tweets

The visualization demonstrated clear differences in vocabulary between the two classes.

---

## 9.4 TF-IDF + Logistic Regression

TF-IDF features were used with Logistic Regression.

### Results

```text
Accuracy  : 82.67%
Precision : 85.20%
Recall    : 72.17%
F1 Score  : 78.15%
```

Confusion Matrix:

```text
[[787,  82],
 [182, 472]]
```

---

## 9.5 GloVe + LSTM

Pretrained GloVe embeddings were integrated with an LSTM neural network.

### Architecture

```text
GloVe Embedding
       ↓
SpatialDropout1D
       ↓
LSTM (64)
       ↓
Dense (32, ReLU)
       ↓
Dropout
       ↓
Sigmoid Output
```

### Results

```text
Accuracy  : 78.27%
Precision : 77.14%
Recall    : 70.18%
F1 Score  : 73.50%
```

---

# 🏆 Final Model Comparison

| Model                        |   Accuracy |  Precision |     Recall |   F1 Score |
| ---------------------------- | ---------: | ---------: | ---------: | ---------: |
| Naive Bayes — DTM            |     82.40% |     85.48% |     71.10% |     77.63% |
| Naive Bayes — TF-IDF         |     82.21% |     88.07% |     67.74% |     76.58% |
| XGBoost — GloVe              |     79.51% |     78.12% |     72.63% |     75.28% |
| LSTM                         |     76.49% |     76.52% |     65.29% |     70.46% |
| **DistilBERT**               | **85.10%** | **85.06%** | **79.20%** | **82.03%** |
| TF-IDF + Logistic Regression |     82.67% |     85.20% |     72.17% |     78.15% |
| GloVe + LSTM                 |     78.27% |     77.14% |     70.18% |     73.50% |

### 🥇 Best Model

```text
Model    : DistilBERT
Accuracy : 85.10%
F1 Score : 82.03%
```

---

# 🛠️ Technologies Used

* Python
* Google Colab
* Pandas
* NumPy
* Matplotlib
* NLTK
* WordCloud
* Scikit-learn
* XGBoost
* TensorFlow / Keras
* PyTorch
* Hugging Face Transformers
* Hugging Face Datasets
* GloVe Word Embeddings
* DistilBERT

---

# 📁 Project Structure

```text
NLP-Disaster-Tweets-Classification/
│
├── NLP_Project_Data_Science_MITM.ipynb
├── disaster_tweets.csv
├── requirements.txt
└── README.md
```

> The large GloVe embedding files are not stored in the repository. They can be downloaded automatically when running the appropriate notebook section.

---

# ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/YOUR-USERNAME/NLP-Disaster-Tweets-Classification.git
```

Navigate to the project:

```bash
cd NLP-Disaster-Tweets-Classification
```

Install dependencies:

```bash
pip install -r requirements.txt
```

The project can also be run directly using **Google Colab**.

---

# 📦 Requirements

```text
pandas
numpy
matplotlib
nltk
wordcloud
scikit-learn
xgboost
tensorflow
torch
transformers
datasets
accelerate
evaluate
```

---

# 📈 Key Findings

* The dataset contains **7,613 tweets** with a reasonably balanced target distribution.
* Disaster tweets generally contain more disaster-specific vocabulary such as `fire`, `bomb`, `flood`, `kill`, and `crash`.
* CountVectorizer and TF-IDF performed strongly with traditional machine-learning algorithms.
* Naive Bayes with DTM achieved **82.40% accuracy**.
* TF-IDF with Logistic Regression improved this slightly to **82.67%**.
* Basic LSTM and GloVe-LSTM models did not outperform the traditional approaches on this dataset.
* Transformer-based contextual representations produced the strongest results.
* **DistilBERT achieved the best overall accuracy of 85.10%.**

---

# ✅ Conclusion

This project demonstrates a complete NLP workflow for classifying disaster-related tweets.

The project progressed from basic text cleaning and token analysis to traditional vectorization techniques, machine-learning classifiers, word embeddings, recurrent neural networks, and finally transformer-based language models.

Among all evaluated models, **DistilBERT achieved the best performance with an accuracy of 85.10% and an F1 score of 82.03%**.

The results demonstrate the advantage of pretrained transformer models in understanding contextual information in short and noisy social-media text.


⭐ If you found this project useful, consider giving the repository a star!
