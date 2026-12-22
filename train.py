"""Train and compare Logistic Regression, Random Forest and a PyTorch neural net."""
import copy, json
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from model import ChurnNet, NUMERIC, encode

torch.manual_seed(42)
df = pd.read_csv("data/synthetic_customer_churn_100k.csv")
X_raw, y = df.drop(columns=["CustomerID", "Churn"]), (df["Churn"] == "Yes").astype(int)
X = encode(X_raw)
columns = list(X.columns)

# train / validation / test = 64 / 16 / 20
X_tv, X_test, y_tv, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_tv, y_tv, test_size=0.2, stratify=y_tv, random_state=42)

def report(name, p):
    r = dict(roc_auc=roc_auc_score(y_test, p), recall=recall_score(y_test, p > 0.5), f1=f1_score(y_test, p > 0.5))
    print(f"{name:20s}" + "  ".join(f"{k}={v:.4f}" for k, v in r.items()))
    return r

results = {}
for name, clf in [("Logistic Regression", make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))),
                  ("Random Forest", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1))]:
    results[name] = report(name, clf.fit(X_train, y_train).predict_proba(X_test)[:, 1])

mean, std = X_train[NUMERIC].mean(), X_train[NUMERIC].std()
def tensor(frame):
    frame = frame.copy()
    frame[NUMERIC] = (frame[NUMERIC] - mean) / std
    return torch.tensor(frame.values.astype(np.float32))

Xtr, Xva, Xte = tensor(X_train), tensor(X_val), tensor(X_test)
ytr = torch.tensor(y_train.values, dtype=torch.float32)
net = ChurnNet(len(columns))
opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
loss_fn = torch.nn.BCEWithLogitsLoss()
best_auc, best_state, wait = 0, None, 0
for epoch in range(60):
    net.train()
    for idx in torch.randperm(len(Xtr)).split(512):
        opt.zero_grad()
        loss_fn(net(Xtr[idx]), ytr[idx]).backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        auc = roc_auc_score(y_val, torch.sigmoid(net(Xva)).numpy())
    print(f"epoch {epoch+1}: val_auc={auc:.4f}")
    if auc > best_auc + 1e-4:
        best_auc, best_state, wait = auc, copy.deepcopy(net.state_dict()), 0
    else:
        wait += 1
        if wait == 8:  # early stopping
            break

net.load_state_dict(best_state)
net.eval()
with torch.no_grad():
    results["Neural Network"] = report("Neural Network", torch.sigmoid(net(Xte)).numpy())

typical = {c: (float(X_raw[c].median()) if X_raw[c].dtype.kind in "if" else str(X_raw[c].mode()[0])) for c in X_raw}
torch.save({"state": net.state_dict(), "columns": columns, "mean": mean.to_dict(),
            "std": std.to_dict(), "typical": typical}, "churn_net.pt")
json.dump(results, open("metrics.json", "w"), indent=2)
