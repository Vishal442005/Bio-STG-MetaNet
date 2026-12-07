"""
Zero-Leakage Subject-Disjoint Cross-Validation Engine for EEG Alcoholism Models.

Key Guarantees:
1. Outer split: Strict subject-disjoint StratifiedGroupKFold / GroupKFold (5 folds).
   Every test fold contains completely unseen subjects (zero overlap verified).
2. Inner validation split: Within each outer training fold, subjects are split
   85%/15% via GroupShuffleSplit for early stopping & checkpoint selection.
   The outer test fold is NEVER used for epoch selection or hyperparameter tuning.
3. Dual evaluation: Computes both trial-level metrics and subject-level
   (probability-averaged per subject) metrics across all outer test folds.
"""

import copy
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit, StratifiedKFold
from src.models import get_model
from src.training.metrics import compute_all_metrics


def train_epoch(model, loader, optimizer, criterion, device, scaler=None):
    """Executes one training epoch with optional mixed precision."""
    model.train()
    total_loss = 0.0
    for X_b, y_b in loader:
        X_b, y_b = X_b.to(device), y_b.to(device)
        optimizer.zero_grad()

        if scaler is not None and device.type == "cuda":
            with torch.amp.autocast(device_type="cuda"):
                logits = model(X_b)
                loss = criterion(logits, y_b)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(X_b)
            loss = criterion(logits, y_b)
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * len(y_b)
    return total_loss / len(loader.dataset)


def evaluate(model, loader, device):
    """Evaluates model, returning targets, binary predictions, positive probabilities, and entropy."""
    model.eval()
    all_preds, all_probs, all_targets, all_ent = [], [], [], []

    with torch.no_grad():
        for X_b, y_b in loader:
            X_b = X_b.to(device)
            logits = model(X_b)
            probs = torch.softmax(logits, dim=-1)
            preds = torch.argmax(logits, dim=-1)
            ent = -torch.sum(probs * torch.log2(probs + 1e-12), dim=-1)

            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())
            all_targets.extend(y_b.numpy())
            all_ent.extend(ent.cpu().numpy())

    return (
        np.array(all_targets),
        np.array(all_preds),
        np.array(all_probs),
        np.array(all_ent),
    )


def compute_subject_level_metrics(y_true, y_probs, subject_ids):
    """Aggregates trial probabilities per subject (mean) and evaluates subject-level diagnosis."""
    uniq_subs = np.unique(subject_ids)
    sub_y, sub_prob, sub_pred = [], [], []
    for s in uniq_subs:
        mask = subject_ids == s
        p_mean = float(np.mean(y_probs[mask]))
        y_sub = int(np.round(np.mean(y_true[mask])))
        sub_y.append(y_sub)
        sub_prob.append(p_mean)
        sub_pred.append(1 if p_mean >= 0.5 else 0)
    return compute_all_metrics(np.array(sub_y), np.array(sub_pred), np.array(sub_prob)), uniq_subs, np.array(sub_y), np.array(sub_prob)


def run_cross_validation(
    X,
    y,
    subject_ids=None,
    model_name="biostg",
    cv_type="group",
    n_splits=5,
    epochs=25,
    batch_size=64,
    lr=1e-3,
    weight_decay=1e-3,
    device=None,
    model_kwargs=None,
    seed=42,
):
    """
    Executes strict subject-disjoint cross-validation with nested subject-disjoint
    inner validation for early stopping (zero outer test-fold leakage).
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if model_kwargs is None:
        model_kwargs = {}

    torch.manual_seed(seed)
    np.random.seed(seed)

    num_channels = X.shape[1]
    time_steps = X.shape[2]

    if cv_type == "group" and subject_ids is not None:
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = list(sgkf.split(X, y, groups=subject_ids))
    elif cv_type == "stratified":
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = list(skf.split(X, y))
    else:
        raise ValueError(f"Unsupported cv_type={cv_type} or missing subject_ids.")

    fold_metrics = []
    sub_fold_metrics = []
    all_oof_preds = np.zeros(len(y), dtype=np.int32)
    all_oof_probs = np.zeros(len(y), dtype=np.float32)
    all_oof_ent = np.zeros(len(y), dtype=np.float32)
    param_count = 0

    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None
    start_time = time.time()

    for fold, (train_idx, test_idx) in enumerate(splits, 1):
        # Hard leak-free assertion for subject-disjoint protocol
        if cv_type == "group" and subject_ids is not None:
            train_subs = set(subject_ids[train_idx])
            test_subs = set(subject_ids[test_idx])
            assert len(train_subs & test_subs) == 0, f"Leakage detected in fold {fold}!"

            # Nested subject-disjoint inner validation split for checkpoint selection
            gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed + fold)
            inner_tr_rel, inner_val_rel = next(gss.split(X[train_idx], y[train_idx], groups=subject_ids[train_idx]))
            inner_tr_idx = train_idx[inner_tr_rel]
            inner_val_idx = train_idx[inner_val_rel]
            assert len(set(subject_ids[inner_tr_idx]) & set(subject_ids[inner_val_idx])) == 0
        else:
            # Stratified inner split when explicitly running trial-level ablation
            inner_skf = StratifiedKFold(n_splits=6, shuffle=True, random_state=seed + fold)
            inner_tr_rel, inner_val_rel = next(inner_skf.split(X[train_idx], y[train_idx]))
            inner_tr_idx = train_idx[inner_tr_rel]
            inner_val_idx = train_idx[inner_val_rel]

        # Class-weighted loss on inner training fold to handle 77 AUD vs 45 CTL imbalance fairly
        y_tr_inner = y[inner_tr_idx]
        n0 = max(1, int(np.sum(y_tr_inner == 0)))
        n1 = max(1, int(np.sum(y_tr_inner == 1)))
        w0 = (n0 + n1) / (2.0 * n0)
        w1 = (n0 + n1) / (2.0 * n1)
        class_weights = torch.tensor([w0, w1], dtype=torch.float32, device=device)

        X_tr_t = torch.as_tensor(X[inner_tr_idx], dtype=torch.float32)
        y_tr_t = torch.as_tensor(y[inner_tr_idx], dtype=torch.long)
        X_iv_t = torch.as_tensor(X[inner_val_idx], dtype=torch.float32)
        y_iv_t = torch.as_tensor(y[inner_val_idx], dtype=torch.long)
        X_te_t = torch.as_tensor(X[test_idx], dtype=torch.float32)
        y_te_t = torch.as_tensor(y[test_idx], dtype=torch.long)

        model = get_model(model_name, num_channels=num_channels, time_steps=time_steps, **model_kwargs).to(device)
        if fold == 1:
            param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        criterion = nn.CrossEntropyLoss(weight=class_weights)

        best_inner_auc = -1.0
        best_state = copy.deepcopy(model.state_dict())
        no_improve = 0
        patience = 6
        n_tr = len(X_tr_t)

        for _ in range(epochs):
            model.train()
            perm = torch.randperm(n_tr)
            for i in range(0, n_tr, batch_size):
                idx = perm[i : i + batch_size]
                X_b = X_tr_t[idx].to(device, non_blocking=True)
                y_b = y_tr_t[idx].to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None and device.type == "cuda":
                    with torch.amp.autocast(device_type="cuda"):
                        logits = model(X_b)
                        loss = criterion(logits, y_b)
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    logits = model(X_b)
                    loss = criterion(logits, y_b)
                    loss.backward()
                    optimizer.step()
            scheduler.step()

            model.eval()
            iv_preds, iv_probs = [], []
            with torch.no_grad():
                for i in range(0, len(X_iv_t), batch_size):
                    X_b = X_iv_t[i : i + batch_size].to(device, non_blocking=True)
                    with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
                        logits = model(X_b)
                    probs = torch.softmax(logits.float(), dim=-1)
                    iv_preds.append(torch.argmax(probs, dim=-1).cpu().numpy())
                    iv_probs.append(probs[:, 1].cpu().numpy())
            iv_m = compute_all_metrics(y_iv_t.numpy(), np.concatenate(iv_preds), np.concatenate(iv_probs))
            if iv_m["roc_auc"] > best_inner_auc + 1e-4:
                best_inner_auc = iv_m["roc_auc"]
                best_state = copy.deepcopy(model.state_dict())
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

        # Evaluate frozen inner-best checkpoint ONCE on completely unseen outer test fold
        model.load_state_dict(best_state)
        model.eval()
        te_preds, te_probs, te_ent = [], [], []
        with torch.no_grad():
            for i in range(0, len(X_te_t), batch_size):
                X_b = X_te_t[i : i + batch_size].to(device, non_blocking=True)
                with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
                    logits = model(X_b)
                probs = torch.softmax(logits.float(), dim=-1)
                ent = -torch.sum(probs * torch.log2(probs + 1e-12), dim=-1)
                te_preds.append(torch.argmax(probs, dim=-1).cpu().numpy())
                te_probs.append(probs[:, 1].cpu().numpy())
                te_ent.append(ent.cpu().numpy())
        y_t = y_te_t.numpy()
        y_p = np.concatenate(te_preds)
        y_pr = np.concatenate(te_probs)
        y_ent = np.concatenate(te_ent)

        all_oof_preds[test_idx] = y_p
        all_oof_probs[test_idx] = y_pr
        all_oof_ent[test_idx] = y_ent

        fold_m = compute_all_metrics(y_t, y_p, y_pr)
        fold_m["fold"] = fold
        fold_metrics.append(fold_m)

        if subject_ids is not None:
            sub_m, _, _, _ = compute_subject_level_metrics(y_t, y_pr, subject_ids[test_idx])
            sub_m["fold"] = fold
            sub_fold_metrics.append(sub_m)

    total_time = time.time() - start_time
    df_folds = pd.DataFrame(fold_metrics)

    summary = {
        "model": model_name,
        "cv_type": cv_type,
        "channels": num_channels,
        "params": param_count,
        "accuracy_mean": df_folds["accuracy"].mean(),
        "accuracy_std": df_folds["accuracy"].std(),
        "sensitivity_mean": df_folds["sensitivity"].mean(),
        "sensitivity_std": df_folds["sensitivity"].std(),
        "specificity_mean": df_folds["specificity"].mean(),
        "specificity_std": df_folds["specificity"].std(),
        "precision_mean": df_folds["precision"].mean(),
        "precision_std": df_folds["precision"].std(),
        "f1_mean": df_folds["f1_score"].mean(),
        "f1_std": df_folds["f1_score"].std(),
        "kappa_mean": df_folds["kappa"].mean(),
        "kappa_std": df_folds["kappa"].std(),
        "roc_auc_mean": df_folds["roc_auc"].mean(),
        "roc_auc_std": df_folds["roc_auc"].std(),
        "total_time_sec": total_time,
    }

    if subject_ids is not None and len(sub_fold_metrics) > 0:
        df_sub = pd.DataFrame(sub_fold_metrics)
        summary["subject_acc_mean"] = df_sub["accuracy"].mean()
        summary["subject_acc_std"] = df_sub["accuracy"].std()
        summary["subject_auc_mean"] = df_sub["roc_auc"].mean()
        summary["subject_auc_std"] = df_sub["roc_auc"].std()

    return summary, df_folds, (all_oof_preds, all_oof_probs, all_oof_ent)
