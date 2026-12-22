# 📉 Customer Churn Prediction with Deep Learning + LLM

![Python](https://img.shields.io/badge/Python-3.13-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Neural%20Net-red)
![Streamlit](https://img.shields.io/badge/Streamlit-App-ff4b4b)
![LLM](https://img.shields.io/badge/LLM-Groq-orange)

Predicts whether a customer will leave, shows what drives the risk, and uses an LLM to suggest how to keep them.

**Jump to:** [How it works](#-how-it-works) · [Results](#-results) · [Run it](#-run-it) · [Try it](#-try-it) · [Limitations](#-limitations)

## 🔄 How it works

```mermaid
flowchart LR
    A[Customer details] --> B[PyTorch neural network]
    B --> C[Churn probability]
    C --> D[Feature effects]
    D --> E[LLM on Groq]
    E --> F[Explanation, actions and email]
```

## 📊 Results

Tested on 20% of 100,000 synthetic records, with a 0.5 threshold for Recall and F1.

| Model | ROC-AUC | Recall | F1 |
|---|---|---|---|
| Logistic Regression | 0.772 | 0.465 | 0.526 |
| Random Forest | 0.788 | 0.507 | 0.558 |
| **Neural Network** | **0.799** | **0.532** | **0.588** |

## 🚀 Run it

<details>
<summary><b>Click for setup steps (Windows)</b></summary>

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

To retrain the model, run `python train.py`.

</details>

<details>
<summary><b>Click to set up the LLM</b></summary>

1. Create an API key at [console.groq.com](https://console.groq.com).
2. Paste it into the **Groq API key** box in the app, or set `GROQ_API_KEY`.
3. Click **Explain and suggest retention plan**.

Never commit your key. Customer details are sent to Groq.

</details>

## 🧪 Try it

<details>
<summary><b>Click for a high-risk sample customer</b></summary>

| Field | Value |
|---|---|
| Age | 40 |
| Gender | Male |
| Tenure | 2 |
| Monthly Charges | 120 |
| Contract | Month-to-month |
| Payment Method | Electronic check |
| Total Charges | 240 |

Expected churn probability: about 96%.

</details>

## 📁 Project files

<details>
<summary><b>Click to see what each file does</b></summary>

| File | Purpose |
|---|---|
| `app.py` | Streamlit interface |
| `model.py` | Neural network and prediction |
| `train.py` | Trains and compares the three models |
| `llm.py` | LLM prompt and API call |
| `churn_net.pt` | Trained network |
| `metrics.json` | Test results |

</details>

## ⚠️ Limitations

- The data is synthetic, so results may not hold for real customers.
- Recall is about 53%, so many churners are missed at the 0.5 threshold.
- LLM text should be checked by a person before sending.

