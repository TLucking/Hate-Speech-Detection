# Detecting Hate Speech: Tackling the Long Tail with RoBERTa + Focal Loss

A deep-learning pipeline to detect hate speech on Twitter/X, with a special focus on rare (long-tail) cases. We fine-tune **RoBERTa** for binary classification and use **Focal Loss** to counter heavy class imbalance; **Optuna** drives hyperparameter search. On the benchmark dataset built from Hatebase terms (≈24.8k labeled tweets; ~5.8% hate), the approach delivers strong minority-class performance and competitive overall scores. 

---

## 🎯 Highlights

* **Problem**: Rare, context-light hate speech instances in imbalanced data (the “long tail”). 
* **Model**: `roberta-base` → `TFRobertaForSequenceClassification` (2 labels). 
* **Loss**: **Focal Loss** with per-class weights to emphasize hard/rare examples.
* **HPO**: **Optuna** search over `gamma` and `alpha` (example best: `gamma≈4.98`, `alpha≈0.66`).
* **Results (per-class F1)**: Non-hate **0.978**, Hate **0.892** (precision/recall balanced for both). 
* **Overall (vs. baselines)**: F1 **0.94**, Acc **0.96**—outperforming SVM, Naive Bayes, CNN, and vanilla BERT on the same data. 

---

## 🗂️ Repository Structure

```
.
├─ HS_LongTail_Optuna.py    # End-to-end train + Optuna HPO + evaluation/plots
├─ HS_LongTail_Video.py     # Train with fixed best hyperparams + evaluation/plots
├─ EE559_Report_AddressingRareInstances_Gr38.pdf   # Project report
```

> Note: The scripts currently point to a local Windows path. Change `data_path` to `data/labeled_data.csv` (or your own path) before running.

---

## 📦 Setup

**Requirements**

* Python 3.9–3.11
* TensorFlow 2.12+ (CPU or GPU)
* `transformers`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, **`optuna`** (for the HPO script)

**Install**

```bash
python -m venv .venv
source .venv/bin/activate               # on Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install tensorflow transformers pandas scikit-learn matplotlib seaborn optuna
```

---

## 📚 Dataset

We use the widely referenced Twitter/X dataset compiled via the **Hatebase** lexicon (24,802 labeled tweets; ~94.2% non-hate vs ~5.8% hate). Following prior work, we merge “offensive but not hate” into **Non-Hate** to create a **binary** label. Put the CSV at `data/labeled_data.csv`.

---

## 🧠 Approach

1. **Preprocessing**: Lowercase + keep alphanumeric/whitespace.
2. **Tokenizer/Encoder**: `roberta-base` tokenizer; max length 128.
3. **Model**: `TFRobertaForSequenceClassification(num_labels=2)`. 
4. **Loss**: **Focal Loss** with class weights computed from training distribution. Hyperparameters:

   * `gamma` ∈ [0, 5], `alpha` ∈ [0, 1] (searched via Optuna).
   * Example best (from saved run): `gamma=4.979...`, `alpha=0.661...`. 
5. **Optimization**: Adam (`1e-5`), early stopping on validation loss.

---

## 🚀 Quickstart

### 1) Train + Hyperparameter Search (Optuna)

```bash
python HS_LongTail_Optuna.py
```

* Runs 40 trials over `gamma`/`alpha`, trains, evaluates on a hold-out split, and reports the best weighted F1.
* Saves plots (optimization curve, confusion matrix) and prints a full classification report.
* **Heads-up**: The provided script uses `optuna` but doesn’t import it. Add `import optuna` at the top if missing. 

### 2) Train with Best Hyperparameters

```bash
python HS_LongTail_Video.py
```

* Uses the recorded best `gamma`/`alpha`, trains with early stopping, saves the model & tokenizer to `HS_model/`, and prints metrics + confusion matrix. 

---

## 📈 Results

**Per-class (best model)**

* **Non-Hate** — Precision **0.977**, Recall **0.979**, F1 **0.978**
* **Hate** — Precision **0.896**, Recall **0.888**, F1 **0.892** 

**Overall comparison (same dataset)**

|                    Model | Precision |  Recall  |    F1    | Accuracy |   |
| -----------------------: | :-------: | :------: | :------: | :------: | - |
|                      SVM |    0.91   |   0.67   |   0.77   |   0.92   |   |
|              Naive Bayes |    1.00   |   0.46   |   0.63   |   0.89   |   |
|                      CNN |    0.90   |   0.65   |   0.76   |   0.92   |   |
|                     BERT |    0.88   |   0.75   |   0.81   |   0.94   |   |
| **RoBERTa + Focal Loss** |  **0.93** | **0.94** | **0.94** | **0.96** |   |

---

## 🔍 Inference Example

Load the saved weights and run a quick prediction:

```python
from transformers import RobertaTokenizer, TFRobertaForSequenceClassification
import tensorflow as tf

model_dir = "HS_model"  # adjust if different
tokenizer = RobertaTokenizer.from_pretrained(model_dir)
model = TFRobertaForSequenceClassification.from_pretrained(model_dir)

texts = [
    "We should treat everyone with respect.",
    "only lesbians get their nips pierced ew"   # example of tricky phrasing
]
enc = tokenizer(texts, padding=True, truncation=True, return_tensors="tf")
logits = model(enc).logits
preds = tf.argmax(logits, axis=1).numpy()  # 0=Non-Hate, 1=Hate
print(list(zip(texts, preds)))
```

> The report discusses typical failure modes around **acronyms** (e.g., “ATG”) and **interjections** (e.g., “ew”), which can obscure hateful intent without broader context. 

---

## ⚖️ Limitations & Future Work

* **Binary labels**: current setup distinguishes only *Hate* vs *Non-Hate* (offensive but non-hate is merged). Multi-class granularity would be valuable. 
* **Acronyms/interjections**: edge cases remain challenging; domain-specific pretraining or data augmentation could help. 
* **Single-dataset evaluation**: broader, cross-domain validation is recommended. 

---

## 🙏 Acknowledgements

* Dataset originally collected using the **Hatebase** lexicon; labels consolidated for binary classification following prior work. 
* Built with **Hugging Face Transformers**, **TensorFlow/Keras**, **Optuna**, and **scikit-learn**.

