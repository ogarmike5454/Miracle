"""Ablation: remove only Prow label commands (/kind, /sig, ... lines) and keep all other template text.

Usage: python -I scripts/ablation_label_commands.py data/all_repos_combined.csv results
Writes results/ablation_label_commands.csv (pooled 5x5 CV, within-repository 5x5 CV, transfer).
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

sys.path.insert(0, str(Path(__file__).parent))
from common import load, vectorizer, models, scores, SLASH_CMD, SEED

DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2])
df = load(DATA)
df["text_nocmd"] = (df["title"].str.strip() + " " + df["body"].map(lambda t: SLASH_CMD.sub(" ", t)).str.strip()).str.strip()
y = df["is_bug"].to_numpy()
changed = df["text_nocmd"] != df["text"]
rows = [dict(analysis="reports_with_label_commands", repo=r, is_bug=b, value=int((changed & (df.repo == r) & (df.is_bug == b)).sum()))
        for r in ["kubernetes", "eclipse"] for b in [1, 0]]
MODELS = ["LR", "Linear SVM", "MNB"]

# Pooled 5x5 CV, same folds as run_experiments.py (stratified by repository and class)
folds = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED).split(df, df["strata"]))
for variant, col in [("combined", "text"), ("no_label_commands", "text_nocmd")]:
    X = df[col].values
    res = {m: [] for m in MODELS}; resk = {m: [] for m in MODELS}; rese = {m: [] for m in MODELS}
    for tr, te in folds:
        vec = vectorizer(5); Xtr = vec.fit_transform(X[tr]); Xte = vec.transform(X[te])
        for m in MODELS:
            mdl = clone(models()[m]).fit(Xtr, y[tr]); p = mdl.predict(Xte)
            res[m].append(f1_score(y[te], p, average="macro"))
            for repo, store in [("kubernetes", resk), ("eclipse", rese)]:
                mk = df.repo.values[te] == repo
                store[m].append(f1_score(y[te][mk], p[mk], average="macro"))
    for m in MODELS:
        for scope, v in [("all", res[m]), ("kubernetes", resk[m]), ("eclipse", rese[m])]:
            rows.append(dict(analysis="pooled_cv_macro_f1", variant=variant, model=m, repo=scope,
                             value=float(np.mean(v)), sd=float(np.std(v, ddof=1))))

# Within-repository 5x5 CV (LR)
for repo in ["kubernetes", "eclipse"]:
    sub = df[df.repo == repo].reset_index(drop=True); ys = sub.is_bug.to_numpy()
    for variant, col in [("combined", "text"), ("no_label_commands", "text_nocmd")]:
        X = sub[col].values; v = []
        for tr, te in RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED).split(sub, ys):
            vec = vectorizer(3); mdl = clone(models()["LR"]).fit(vec.fit_transform(X[tr]), ys[tr])
            v.append(f1_score(ys[te], mdl.predict(vec.transform(X[te])), average="macro"))
        rows.append(dict(analysis="within_repo_cv_macro_f1", variant=variant, model="LR", repo=repo,
                         value=float(np.mean(v)), sd=float(np.std(v, ddof=1))))

# Directional transfer (LR, default threshold)
for src, tgt in [("kubernetes", "eclipse"), ("eclipse", "kubernetes")]:
    S, T = df[df.repo == src], df[df.repo == tgt]
    for variant, col in [("combined", "text"), ("no_label_commands", "text_nocmd")]:
        vec = vectorizer(3); Xs = vec.fit_transform(S[col].values); Xt = vec.transform(T[col].values)
        mdl = clone(models()["LR"]).fit(Xs, S.is_bug.values); p = mdl.predict(Xt); s = scores(mdl, Xt)
        rows.append(dict(analysis="transfer_macro_f1", variant=variant, model="LR", repo=f"{src}->{tgt}",
                         value=f1_score(T.is_bug.values, p, average="macro"), auc=roc_auc_score(T.is_bug.values, s),
                         pred_bug_share=float(p.mean())))

out = pd.DataFrame(rows); out.to_csv(OUT / "ablation_label_commands.csv", index=False)
print(out.round(3).to_string(index=False))
