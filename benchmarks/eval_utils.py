"""Shared evaluation metrics and HuggingFace Datasets Server loader (pure NumPy/SciPy)."""

import numpy as np
import requests
from scipy.stats import pearsonr


def fetch_hf_rows(dataset: str, split: str, total: int, config: str = "default"):
    """Fetch rows from HuggingFace Datasets Server REST API without requiring `datasets`."""
    rows = []
    offset = 0
    headers = {"User-Agent": "Polar-Prism-Semantic-Space/3.6"}
    while len(rows) < total:
        length = min(100, total - len(rows))
        url = (
            f"https://datasets-server.huggingface.co/rows?"
            f"dataset={dataset}&config={config}&split={split}&offset={offset}&length={length}"
        )
        try:
            r = requests.get(url, headers=headers, timeout=20)
        except requests.exceptions.SSLError:
            import urllib3
            urllib3.disable_warnings()
            r = requests.get(url, headers=headers, timeout=20, verify=False)
        r.raise_for_status()
        batch = [x["row"] for x in r.json().get("rows", [])]
        if not batch:
            break
        rows.extend(batch)
        offset += len(batch)
    return rows


def adjusted_rand_index(labels_true, labels_pred) -> float:
    labels_true = np.asarray(labels_true)
    labels_pred = np.asarray(labels_pred)
    n = len(labels_true)
    classes = np.unique(labels_true)
    clusters = np.unique(labels_pred)
    ct = np.zeros((len(classes), len(clusters)), dtype=np.int64)
    c_map = {c: i for i, c in enumerate(classes)}
    k_map = {k: i for i, k in enumerate(clusters)}
    for t, p in zip(labels_true, labels_pred):
        ct[c_map[t], k_map[p]] += 1

    def comb2(x):
        return x * (x - 1) // 2

    sc = comb2(ct.sum(axis=1)).sum()
    sk = comb2(ct.sum(axis=0)).sum()
    sa = comb2(ct).sum()
    tot = comb2(n)
    exp = (sc * sk) / tot if tot > 0 else 0.0
    mx = 0.5 * (sc + sk)
    return float((sa - exp) / (mx - exp)) if abs(mx - exp) > 1e-12 else 0.0


def normalized_mutual_info(labels_true, labels_pred) -> float:
    labels_true = np.asarray(labels_true)
    labels_pred = np.asarray(labels_pred)
    n = len(labels_true)
    classes = np.unique(labels_true)
    clusters = np.unique(labels_pred)
    ct = np.zeros((len(classes), len(clusters)), dtype=np.float64)
    c_map = {c: i for i, c in enumerate(classes)}
    k_map = {k: i for i, k in enumerate(clusters)}
    for t, p in zip(labels_true, labels_pred):
        ct[c_map[t], k_map[p]] += 1.0
    p_ij = ct / n
    p_i = p_ij.sum(axis=1, keepdims=True)
    p_j = p_ij.sum(axis=0, keepdims=True)
    nz = p_ij > 0
    mi = np.sum(p_ij[nz] * np.log(p_ij[nz] / (p_i @ p_j)[nz]))
    h_i = -np.sum(p_i[p_i > 0] * np.log(p_i[p_i > 0]))
    h_j = -np.sum(p_j[p_j > 0] * np.log(p_j[p_j > 0]))
    return float(2.0 * mi / (h_i + h_j)) if (h_i + h_j) > 1e-12 else 0.0


def roc_auc(y_true, y_score) -> float:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def partial_corr(x, y, z) -> float:
    """Partial Pearson r(x, y | z) via OLS residualization."""
    A = np.column_stack([np.ones(len(z)), z])
    rx = x - A @ np.linalg.lstsq(A, x, rcond=None)[0]
    ry = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    return float(pearsonr(rx, ry)[0])
