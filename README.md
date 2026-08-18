# 📝 Next Word Predictor: Shakespearean Text Generation

An end-to-end Deep Learning & Natural Language Processing (NLP) application that predicts the next word in a sentence sequence based on language models trained on Shakespeare's play *Hamlet*. Featuring a trained Gated Recurrent Unit (GRU) / LSTM neural network with Keras/TensorFlow and an interactive web interface powered by Streamlit.

**[Try the Live Demo](https://lstm-next-word-predictor-eipybe2ycssatz7ht2r53j.streamlit.app/)**
---

## 📌 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Project Structure](#-project-structure)
- [Dataset](#-dataset)
- [Model Architecture & Pipeline](#-model-architecture--pipeline)
- [Installation & Setup](#-installation--setup)
- [Usage](#-usage)
- [Model Performance & Evaluation](#-model-performance--evaluation)
- [Technical Insights & Observations](#-technical-insights--observations)
- [Future Enhancements](#-future-enhancements)
- [License & Acknowledgments](#-license--acknowledgments)

---

## 🔍 Overview

Language modeling is a core task in NLP where the goal is to compute the probability distribution over a vocabulary to predict the continuation of a given text prompt. 

This project demonstrates the complete machine learning lifecycle:
1. **Data Ingestion & Cleaning**: Fetching text corpus from the NLTK Gutenberg library.
2. **Feature Engineering**: Tokenizing text, generating cumulative N-gram sequences, and applying sequence pre-padding.
3. **Model Development**: Building and training deep recurrent neural networks (LSTM & GRU) with Keras/TensorFlow.
4. **Serialization**: Saving the trained model artifacts (`.h5`) and tokenizer mappings (`.pickle`).
5. **Web Deployment**: Building a user-friendly UI with Streamlit for interactive real-time predictions.

---

## ✨ Features

- 🎭 **Shakespearean Context**: Trained specifically on the vocabulary and syntax of *Hamlet*.
- ⚡ **Cached Inference**: Utilizes `@st.cache_resource` in Streamlit for near-instantaneous model loading.
- 🎨 **Clean Web Interface**: Styled UI built with custom CSS cards, styled buttons, and dynamic text displays.
- 📏 **Dynamic Sequence Handling**: Accepts text inputs of varying lengths and dynamically pads/truncates inputs to match the model's sequence input shape.

---

## 📂 Project Structure

```bash
LSTM RNN/
├── app.py                  # Streamlit web application script
├── experiments.ipynb       # Jupyter notebook for data preprocessing & model training
├── hamlet.txt              # Raw text dataset (Shakespeare's Hamlet)
├── next_word_lstm.h5       # Trained Keras neural network model weights
├── tokenizer.pickle        # Serialized Keras Tokenizer object (4,817 unique words)
├── requirements.txt        # Python dependency specifications
└── README.md               # Project documentation
```

---

## 📚 Dataset

- **Source**: `nltk.corpus.gutenberg.raw('shakespeare-hamlet.txt')`
- **Size**: ~162 KB (~30,000+ words)
- **Vocabulary**: 4,817 unique indexed words (total dimensions: 4,818 including index 0 padding).

---

## 🧠 Model Architecture & Pipeline

### Data Preprocessing Workflow

```
[Raw Hamlet Text] ➔ [Line-by-Line Tokenization] ➔ [Cumulative N-Gram Sequences]
                                                            │
                                                            ▼
[Categorical One-Hot Target (Y)] ◄─ [Train/Test Split] ◄─ [Pre-Padding (maxlen = 14)]
```

1. **Tokenization**: Text is converted into integer sequences using Keras `Tokenizer`.
2. **N-Gram Generation**: For every line of text, sliding N-grams are produced (e.g., `["to"]` ➔ `["to", "be"]` ➔ `["to", "be", "or"]`).
3. **Pre-Padding**: Sequences are zero-padded at the start (`padding='pre'`) to ensure a fixed sequence input vector of `maxlen = 14`.
4. **Splitting**: Features $X$ (first 13 tokens) and Target $Y$ (14th token) are split 80% for training and 20% for validation.

### Neural Network Layers

The model is constructed using a Sequential Keras architecture:

| Layer # | Layer Type | Output Shape | Parameters | Description |
| :---: | :--- | :--- | :---: | :--- |
| **1** | `Embedding` | `(None, 13, 100)` | 481,800 | Maps token indices to 100-dimensional continuous dense vectors. |
| **2** | `GRU` | `(None, 13, 150)` | 113,400 | First recurrent layer with `return_sequences=True` for sequence learning. |
| **3** | `Dropout` | `(None, 13, 150)` | 0 | Regularization layer ($p=0.2$) to prevent over-fitting. |
| **4** | `GRU` | `(None, 100)` | 75,600 | Second recurrent layer aggregating final sequence state vector. |
| **5** | `Dense` | `(None, 4818)` | 486,618 | Softmax output layer generating class probability across vocabulary. |

- **Total Parameters**: 1,157,420 (4.42 MB)
- **Loss Function**: `categorical_crossentropy`
- **Optimizer**: `adam`

---

## ⚙️ Installation & Setup

### Prerequisites

- **Python 3.8+** installed on your system.
- `pip` or `virtualenv`.

### Step-by-Step Installation

1. **Clone or Navigate to the Project Directory**:
   ```bash
   cd "path/to/LSTM RNN"
   ```

2. **Create and Activate a Virtual Environment** *(recommended)*:
   ```bash
   # macOS / Linux
   python3 -m venv venv
   source venv/bin/activate

   # Windows
   python -m venv venv
   venv\Scripts\activate
   ```

3. **Install Required Packages**:
   ```bash
   pip install -r requirements.txt
   ```

---

## 🚀 Usage

### 1. Running the Streamlit Web Application

To launch the web user interface:

```bash
streamlit run app.py
```

Once executed, open your browser at `http://localhost:8501`. Enter a sequence prompt (e.g., *"To be or not to"*) and click **Predict Next Word** to receive the prediction.

### 2. Retraining or Experimenting in Jupyter Notebook

To explore model training, modify architectures, or test hyperparameter tuning:

```bash
jupyter notebook experiments.ipynb
```

---

## 🌐 Deploying to Streamlit Community Cloud (Free Cloud Hosting)

Follow these steps to deploy your app live on the internet so anyone can access it:

### Step 1: Push Code to GitHub
1. Initialize Git and create a repository on GitHub:
   ```bash
   git init
   git add .
   git commit -m "Initial commit for Next Word Predictor"
   ```
2. Link your GitHub repository and push your code:
   ```bash
   git branch -M main
   git remote add origin https://github.com/<your-username>/<your-repo-name>.git
   git push -u origin main
   ```
   *(Note: Ensure `next_word_lstm.h5`, `tokenizer.pickle`, `app.py`, and `requirements.txt` are included in the commit).*

### Step 2: Deploy on Streamlit Cloud
1. Go to **[share.streamlit.io](https://share.streamlit.io/)** and sign in with your GitHub account.
2. Click the **"New app"** button.
3. Select your repository (`<your-username>/<your-repo-name>`), branch (`main`), and set Main file path to **`app.py`**.
4. Click **Deploy!**. Streamlit will install the dependencies from `requirements.txt` and launch your live app with a public URL.

---

## 📊 Technical Insights & Observations

> [!NOTE]
> **Model Type Alignment**:
> Although the model file is named `next_word_lstm.h5`, inspecting the saved model architecture reveals that it consists of **GRU (Gated Recurrent Unit)** layers. This occurred because the GRU cell in `experiments.ipynb` was executed after the LSTM cell, overwriting the saved model variable prior to export.

> [!TIP]
> **Input Normalization**:
> The Keras Tokenizer converts input tokens to lowercase during fitting. When using `app.py`, ensuring input text is lowercased optimizes index retrieval for words in the vocabulary.

---

## 🔮 Future Enhancements

- [ ] **Top-K & Top-P Sampling**: Expand predictions from a single argmax word to top 3 or top 5 candidate words with percentage confidence scores.
- [ ] **Multi-Word Generation**: Allow users to specify how many words to generate sequentially (text completion).
- [ ] **Expanded Corpus**: Train on a larger literature corpus (e.g., Complete Works of Shakespeare) for richer context generation.
- [ ] **Transformer Architecture**: Experiment with positional encoding and multi-head attention mechanisms (Mini-GPT architecture).

---

## 📄 License & Acknowledgments

- **Dataset**: Provided by [NLTK Project](https://www.nltk.org/) via Project Gutenberg.
- **Frameworks**: [TensorFlow](https://www.tensorflow.org/), [Keras](https://keras.io/), and [Streamlit](https://streamlit.io/).
