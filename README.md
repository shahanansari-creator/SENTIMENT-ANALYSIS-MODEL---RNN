# SENTIMENT-ANALYSIS-MODEL---RNN

# 🎬 IMDB Movie Review Sentiment Analysis using RNN

[![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-Built--in-D00000?logo=keras&logoColor=white)](https://keras.io/)
[![Google Colab](https://img.shields.io/badge/Google%20Colab-Notebook-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/)

A deep learning project that classifies IMDB movie reviews as **positive** or **negative** using a Recurrent Neural Network (RNN) built with TensorFlow and Keras. The project covers the full ML pipeline — data loading, preprocessing, model design, training, evaluation, and inference — implemented in a clean, well-documented Google Colab notebook.

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Dataset](#-dataset)
- [Project Structure](#-project-structure)
- [Model Architecture](#-model-architecture)
- [Setup & Usage](#-setup--usage)
- [Training Configuration](#-training-configuration)
- [Results](#-results)
- [Notebook Walkthrough](#-notebook-walkthrough)
- [Limitations & Future Work](#-limitations--future-work)
- [Dependencies](#-dependencies)


---

## 🔍 Overview

**Sentiment analysis** is a core NLP task that extracts subjective meaning from text. This project trains an RNN to read a movie review and predict whether it expresses a positive or negative opinion.

**Why RNN?**
Unlike bag-of-words models, an RNN processes tokens *sequentially*, maintaining a hidden state that captures context across the review. This makes it naturally suited to text classification tasks where word order matters.

**Key highlights:**
- Vocabulary filtered to the **top 10,000 most frequent words**
- All sequences padded/truncated to a **uniform length of 500 tokens**
- Model architecture: `Embedding → SimpleRNN (with dropout) → Dense(sigmoid)`
- Trained with **EarlyStopping** and **ReduceLROnPlateau** callbacks
- Achieves **~85–87% accuracy** on 25,000 held-out test reviews
- Includes a `predict_sentiment()` helper for inference on custom text

---

## 📦 Dataset

The [IMDB Movie Reviews dataset](https://keras.io/api/datasets/imdb/) is built directly into Keras — no manual download required.

| Split | Total | Positive | Negative |
|-------|-------|----------|----------|
| Training | 25,000 | 12,500 (50%) | 12,500 (50%) |
| Test | 25,000 | 12,500 (50%) | 12,500 (50%) |
| **Total** | **50,000** | **25,000** | **25,000** |

Each review is pre-encoded as a list of integer word indices ranked by corpus frequency. The vocabulary is filtered to the top 10,000 words via `imdb.load_data(num_words=10000)`.

**Special tokens:**

| Index | Token | Meaning |
|-------|-------|---------|
| 0 | `<PAD>` | Padding |
| 1 | `<START>` | Sequence start |
| 2 | `<UNK>` | Unknown / out-of-vocabulary word |

---

## 📁 Project Structure

```
imdb-rnn-sentiment/
│
├── IMDB_Sentiment_RNN.ipynb     # Main Google Colab notebook (13 cells)
├── imdb_rnn_model.keras         # Saved trained model (generated after training)
├── README.md                    # This file
└── requirements.txt             # Python dependencies
```

---

## 🏗️ Model Architecture

```
Input (500 integer tokens)
        │
        ▼
┌─────────────────────────────────────┐
│  Embedding Layer                    │
│  input_dim  = 10,000 (vocab size)   │
│  output_dim = 32 (embedding dim)    │
│  input_length = 500                 │
└─────────────────────────────────────┘
        │  Shape: (batch, 500, 32)
        ▼
┌─────────────────────────────────────┐
│  SimpleRNN Layer                    │
│  units     = 32                     │
│  activation = tanh                  │
│  dropout   = 0.2                    │
│  recurrent_dropout = 0.2            │
└─────────────────────────────────────┘
        │  Shape: (batch, 32)
        ▼
┌─────────────────────────────────────┐
│  Dense Layer                        │
│  units     = 1                      │
│  activation = sigmoid               │
└─────────────────────────────────────┘
        │
        ▼
Output: P(positive) ∈ [0, 1]
```

**Total trainable parameters: ~322,113**

| Layer | Parameters |
|-------|-----------|
| Embedding | 10,000 × 32 = 320,000 |
| SimpleRNN | (32 + 32 + 1) × 32 = 2,080 |
| Dense | 32 + 1 = 33 |
| **Total** | **322,113** |

---

## ⚙️ Setup & Usage

### Option 1 — Google Colab (Recommended)

1. Click the badge below to open the notebook directly in Colab:

   [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)

2. Set the runtime to **GPU** for faster training:
   `Runtime → Change runtime type → T4 GPU`

3. Run all cells: `Runtime → Run all`

### Option 2 — Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/your-username/imdb-rnn-sentiment.git
cd imdb-rnn-sentiment

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch Jupyter
jupyter notebook IMDB_Sentiment_RNN.ipynb
```

---

## 🎛️ Training Configuration

All hyperparameters are defined in a single configuration block at the top of the notebook for easy tuning:

| Hyperparameter | Value | Notes |
|----------------|-------|-------|
| `NUM_WORDS` | 10,000 | Top-N vocabulary words |
| `MAX_LEN` | 500 | Tokens per sequence (pad/truncate) |
| `EMBEDDING_DIM` | 32 | Word vector dimensionality |
| `RNN_UNITS` | 32 | Hidden units in SimpleRNN |
| `BATCH_SIZE` | 128 | Samples per gradient update |
| `EPOCHS` | 10 | Maximum training epochs |
| `VALIDATION_SPLIT` | 0.20 | 20% of training data for validation |

**Callbacks:**
- `EarlyStopping` — monitors `val_loss`, patience=3, restores best weights
- `ReduceLROnPlateau` — halves the learning rate on plateau, min_lr=1e-6

---

## 📊 Results

| Metric | Value |
|--------|-------|
| Test Accuracy | **~85–87%** |
| Test Loss (BCE) | ~0.33–0.38 |
| Best Validation Accuracy | ~84–86% |
| Epochs to Convergence | ~5–8 epochs |

The notebook automatically generates accuracy and loss plots after training:

```
Epoch 1/10 — loss: 0.6821 — accuracy: 0.5512 — val_loss: 0.6203 — val_accuracy: 0.6714
Epoch 2/10 — loss: 0.5734 — accuracy: 0.7102 — val_loss: 0.5218 — val_accuracy: 0.7486
...
Epoch 7/10 — loss: 0.3241 — accuracy: 0.8694 — val_loss: 0.3387 — val_accuracy: 0.8561
Early stopping triggered. Restoring best weights.
```

---

## 📓 Notebook Walkthrough

The notebook is structured as 13 sequential, self-contained cells:

| Cell | Stage | Description |
|------|-------|-------------|
| 1 | **Imports** | TensorFlow, Keras, NumPy, Matplotlib; reproducibility seeds |
| 2 | **Config** | Central hyperparameter block |
| 3 | **Load Data** | IMDB dataset via `keras.datasets.imdb.load_data()` |
| 4 | **Explore** | Decode a sample review; class balance check |
| 5 | **Preprocess** | `pad_sequences()` with review-length histogram |
| 6 | **Build Model** | Sequential: Embedding → SimpleRNN → Dense |
| 7 | **Compile** | Adam / Binary Cross-Entropy / Accuracy |
| 8 | **Train** | Fit with validation, callbacks, and progress bars |
| 9 | **Visualise** | Accuracy and loss curves side-by-side |
| 10 | **Evaluate** | Test set accuracy and loss |
| 11 | **Inference** | `predict_sentiment()` on custom review text |
| 12 | **Report** | Formatted summary card with all key metrics |
| 13 | **Save** | `model.save('imdb_rnn_model.keras')` |

---

## 🔮 Custom Inference

After training, use the built-in helper to classify any review:

```python
predict_sentiment("This movie was absolutely fantastic! The acting was superb \
and the story kept me on the edge of my seat. Highly recommend!")

# Output:
# Review   : This movie was absolutely fantastic! The acting was superb...
# Sentiment: POSITIVE ✅  (confidence: 94.3%)
```

```python
predict_sentiment("Terrible film. I wasted two hours of my life. The plot made \
no sense and the characters were completely unlikable.")

# Output:
# Review   : Terrible film. I wasted two hours of my life...
# Sentiment: NEGATIVE ❌  (confidence: 91.7%)
```

**How it works internally:**
1. Tokenises input using the IMDB word index (with +3 offset for reserved tokens)
2. Clips out-of-vocabulary words to `<UNK>` (index 2)
3. Pads the sequence to `MAX_LEN = 500`
4. Passes through the trained model
5. Returns the label and confidence score

---

## ⚠️ Limitations & Future Work

**Current limitations:**
- `SimpleRNN` suffers from vanishing gradients on long sequences, limiting its ability to capture long-range dependencies
- Word embeddings are trained from scratch — no pre-trained semantic knowledge
- Unidirectional processing: future tokens don't inform earlier ones
- No attention mechanism; all time steps contribute equally to classification

**Planned improvements:**

| Enhancement | Expected Benefit |
|-------------|-----------------|
| Replace `SimpleRNN` with `LSTM` / `GRU` | Mitigates vanishing gradient; +3–5% accuracy |
| `Bidirectional` wrapper | Captures context from both directions |
| Pre-trained embeddings (GloVe / Word2Vec) | Richer semantic initialisation |
| Stacked RNN layers (2–3 layers) | Hierarchical sequence feature learning |
| Attention mechanism | Weights sentiment-critical words more heavily |
| Transformer / BERT fine-tuning | State-of-the-art; expected >93% on IMDB |

---

## 📦 Dependencies

```
tensorflow>=2.10.0
numpy>=1.23.0
matplotlib>=3.6.0
```

Install everything with:

```bash
pip install -r requirements.txt
```

> **Note:** No additional dataset downloads are needed — the IMDB dataset loads automatically via `tensorflow.keras.datasets.imdb`.


---

## 🙏 Acknowledgements

- [IMDB Dataset](https://ai.stanford.edu/~amaas/data/sentiment/) — Andrew Maas et al., Stanford AI Lab
- [TensorFlow / Keras Documentation](https://www.tensorflow.org/api_docs/python/tf/keras)
- [Deep Learning with Python](https://www.manning.com/books/deep-learning-with-python) — François Chollet

---

<div align="center">
  <sub>Built with TensorFlow · Keras · Google Colab</sub>
</div>
