"""One-fold smoke test: fit each model once, check API compatibility and timing."""
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from preprocessing import get_design, add_patient_folds  # noqa: E402
from models import build_model, compute_metrics  # noqa: E402

X, y, meta = get_design("S4_full")
fold = add_patient_folds(meta)
tr = fold != 0
va = fold == 0
Xtr, ytr, Xva, yva = X[tr], y[tr], X[va], y[va]
print("train", Xtr.shape, "val", Xva.shape)
for key in sys.argv[1:] or ["lr", "lgbm", "xgb", "catboost", "rf", "mlp"]:
    t0 = time.time()
    m = build_model(key, Xtr)
    m.fit(Xtr, ytr)
    p = m.predict_proba(Xva)[:, 1]
    mt = compute_metrics(yva, p)
    print(f"{key:9s} time={time.time()-t0:6.1f}s roc={mt['roc_auc']:.4f} pr={mt['pr_auc']:.4f} brier={mt['brier']:.4f}")