"""Neural network, preprocessing and prediction helpers."""
import pandas as pd
import torch
from torch import nn

NUMERIC = ["Age", "Tenure", "MonthlyCharges", "TotalCharges"]
CATEGORIES = {
    "Gender": ["Female", "Male", "Other"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaymentMethod": ["Bank transfer", "Credit card", "Electronic check", "Mailed check"],
}

class ChurnNet(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(n_features, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(32, 1))

    def forward(self, x):
        return self.layers(x).squeeze(1)

def encode(df):
    """One-hot encode with fixed categories, so one row encodes like the full dataset."""
    df = df.copy()
    for col, values in CATEGORIES.items():
        df[col] = pd.Categorical(df[col], categories=values)
    return pd.get_dummies(df, columns=list(CATEGORIES), drop_first=True, dtype=float)

def load(path="churn_net.pt"):
    ckpt = torch.load(path, weights_only=True)
    net = ChurnNet(len(ckpt["columns"]))
    net.load_state_dict(ckpt["state"])
    net.eval()
    return net, ckpt

def predict(net, ckpt, customer):
    X = encode(pd.DataFrame([customer]))[ckpt["columns"]]
    for c in NUMERIC:
        X[c] = (X[c] - ckpt["mean"][c]) / ckpt["std"][c]
    with torch.no_grad():
        return torch.sigmoid(net(torch.tensor(X.values.astype("float32")))).item()

def explain(net, ckpt, customer):
    """How much the risk changes compared with a typical value, one feature at a time."""
    base = predict(net, ckpt, customer)
    effects = {f: base - predict(net, ckpt, {**customer, f: ckpt["typical"][f]}) for f in customer}
    return sorted(effects.items(), key=lambda kv: -abs(kv[1]))
