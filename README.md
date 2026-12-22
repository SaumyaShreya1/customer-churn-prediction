# Customer Churn Prediction with Deep Learning and an LLM

Predicts customer churn with a PyTorch neural network, shows what drives each prediction, and uses an LLM to write an explanation, retention actions and a retention email. Built with Streamlit.

## Dataset
100,000 synthetic customer records. Target: `Churn` (Yes / No).

## Results (20% test set)
| Model | ROC-AUC | Recall | F1 |
|---|---|---|---|
| Logistic Regression | 0.772 | 0.465 | 0.526 |
| Random Forest | 0.788 | 0.507 | 0.558 |
| Neural Network | 0.799 | 0.532 | 0.588 |

Recall and F1 use a 0.5 threshold.

## Run
    pip install -r requirements.txt
    python train.py        # writes churn_net.pt and metrics.json
    streamlit run app.py

The LLM button needs a Groq API key, entered in the app or set as `GROQ_API_KEY`.
The customer's details are sent to the LLM provider.

## Tech stack
Python, PyTorch, scikit-learn, pandas, Streamlit, Groq (OpenAI-compatible API)
