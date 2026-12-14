"""Classical ML and PyTorch Deep Learning models for NavIC multipath classification."""

from __future__ import annotations

import copy
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from torch.utils.data import DataLoader, TensorDataset

from src.config import RANDOM_STATE


def set_torch_seed(seed: int = RANDOM_STATE) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_classical_models() -> Dict[str, object]:
    """Return the classical ML benchmark suite matching the ISRO NavIC studies."""
    return {
        "KNN": KNeighborsClassifier(n_neighbors=7, weights="distance", n_jobs=-1),
        "SVM": SVC(C=5.0, kernel="rbf", gamma="scale", cache_size=500, random_state=RANDOM_STATE),
        "RF": RandomForestClassifier(
            n_estimators=100,
            max_depth=18,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "DT": DecisionTreeClassifier(max_depth=16, min_samples_leaf=3, random_state=RANDOM_STATE),
        "NB": GaussianNB(),
        "LR": LogisticRegression(max_iter=1000, C=2.0, random_state=RANDOM_STATE),
    }


class NavICMLP(nn.Module):
    """Deep Artificial Neural Network (ANN) for tabular NavIC multipath classification."""

    def __init__(self, in_features: int, num_classes: int = 3, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PyTorchMLPClassifier:
    """Scikit-learn-style wrapper around NavICMLP with early stopping & class weights."""

    def __init__(
        self,
        in_features: int,
        num_classes: int = 3,
        epochs: int = 20,
        batch_size: int = 1024,
        lr: float = 1.5e-3,
        weight_decay: float = 1e-4,
        patience: int = 5,
        seed: int = RANDOM_STATE,
    ) -> None:
        self.in_features = in_features
        self.num_classes = num_classes
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.patience = patience
        self.seed = seed
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = NavICMLP(in_features, num_classes=num_classes).to(self.device)
        self.history_: Dict[str, list] = {"train_loss": [], "val_loss": [], "val_acc": []}

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "PyTorchMLPClassifier":
        set_torch_seed(self.seed)
        self.model = NavICMLP(self.in_features, num_classes=self.num_classes).to(self.device)

        # Hold out 10% internal validation if none supplied
        if X_val is None or y_val is None:
            rng = np.random.RandomState(self.seed)
            n = len(X_train)
            perm = rng.permutation(n)
            n_val = max(1, int(0.1 * n))
            val_idx, tr_idx = perm[:n_val], perm[n_val:]
            X_tr, y_tr = X_train[tr_idx], y_train[tr_idx]
            X_va, y_va = X_train[val_idx], y_train[val_idx]
        else:
            X_tr, y_tr = X_train, y_train
            X_va, y_va = X_val, y_val

        # Balanced class weights
        counts = np.bincount(y_tr, minlength=self.num_classes).astype(np.float32)
        counts = np.maximum(counts, 1.0)
        weights = counts.sum() / (self.num_classes * counts)
        weight_tensor = torch.tensor(weights, dtype=torch.float32, device=self.device)
        criterion = nn.CrossEntropyLoss(weight=weight_tensor)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs)

        X_tr_t = torch.tensor(X_tr, dtype=torch.float32, device=self.device)
        y_tr_t = torch.tensor(y_tr, dtype=torch.long, device=self.device)
        X_va_t = torch.tensor(X_va, dtype=torch.float32, device=self.device)
        y_va_t = torch.tensor(y_va, dtype=torch.long, device=self.device)

        n_tr = len(X_tr_t)
        best_loss = float("inf")
        best_state = copy.deepcopy(self.model.state_dict())
        wait = 0
        self.history_ = {"train_loss": [], "val_loss": [], "val_acc": []}

        for _ in range(self.epochs):
            self.model.train()
            perm = torch.randperm(n_tr, device=self.device)
            total_loss = 0.0
            for start in range(0, n_tr, self.batch_size):
                idx = perm[start : start + self.batch_size]
                xb, yb = X_tr_t[idx], y_tr_t[idx]
                optimizer.zero_grad()
                logits = self.model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item()) * len(xb)
            scheduler.step()

            self.model.eval()
            with torch.no_grad():
                val_logits = self.model(X_va_t)
                val_loss = float(criterion(val_logits, y_va_t).item())
                val_acc = float((val_logits.argmax(dim=1) == y_va_t).float().mean().item())

            self.history_["train_loss"].append(total_loss / max(n_tr, 1))
            self.history_["val_loss"].append(val_loss)
            self.history_["val_acc"].append(val_acc)

            if val_loss < best_loss - 1e-4:
                best_loss = val_loss
                best_state = copy.deepcopy(self.model.state_dict())
                wait = 0
            else:
                wait += 1
                if wait >= self.patience:
                    break

        self.model.load_state_dict(best_state)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        probs = []
        with torch.no_grad():
            for start in range(0, len(X), 2048):
                xb = torch.tensor(X[start : start + 2048], dtype=torch.float32, device=self.device)
                p = torch.softmax(self.model(xb), dim=1).cpu().numpy()
                probs.append(p)
        return np.vstack(probs) if probs else np.empty((0, self.num_classes))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)


class NavIC1DCNN(nn.Module):
    """Temporal 1D-CNN + BiGRU network over sliding satellite arc windows (B, T, C)."""

    def __init__(self, in_channels: int, num_classes: int = 3, dropout: float = 0.2) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Conv1d(64, 96, kernel_size=3, padding=1),
            nn.BatchNorm1d(96),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(96, 48, num_layers=1, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(
            nn.Linear(96 * 2, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C) -> conv expects (B, C, T)
        z = self.conv(x.transpose(1, 2)).transpose(1, 2)
        seq_out, _ = self.gru(z)
        # Concatenate center/last step and global average pooling
        pooled = torch.cat([seq_out[:, -1, :], seq_out.mean(dim=1)], dim=-1)
        return self.head(pooled)


class PyTorchSequenceClassifier:
    """Wrapper for temporal NavIC1DCNN training on arc-aligned windows (N, T, C)."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int = 3,
        epochs: int = 25,
        batch_size: int = 256,
        lr: float = 1e-3,
        patience: int = 6,
        seed: int = RANDOM_STATE,
    ) -> None:
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.patience = patience
        self.seed = seed
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = NavIC1DCNN(in_channels, num_classes=num_classes).to(self.device)
        self.history_: Dict[str, list] = {"train_loss": [], "val_loss": [], "val_acc": []}

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> "PyTorchSequenceClassifier":
        set_torch_seed(self.seed)
        self.model = NavIC1DCNN(self.in_channels, num_classes=self.num_classes).to(self.device)

        counts = np.bincount(y_train, minlength=self.num_classes).astype(np.float32)
        counts = np.maximum(counts, 1.0)
        weights = torch.tensor(counts.sum() / (self.num_classes * counts), dtype=torch.float32, device=self.device)
        criterion = nn.CrossEntropyLoss(weight=weights)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs)

        X_tr_t = torch.tensor(X_train, dtype=torch.float32, device=self.device)
        y_tr_t = torch.tensor(y_train, dtype=torch.long, device=self.device)
        X_va_t = torch.tensor(X_val, dtype=torch.float32, device=self.device)
        y_va_t = torch.tensor(y_val, dtype=torch.long, device=self.device)

        n_tr = len(X_tr_t)
        best_loss = float("inf")
        best_state = copy.deepcopy(self.model.state_dict())
        wait = 0
        self.history_ = {"train_loss": [], "val_loss": [], "val_acc": []}

        for _ in range(self.epochs):
            self.model.train()
            perm = torch.randperm(n_tr, device=self.device)
            tot_loss = 0.0
            for start in range(0, n_tr, self.batch_size):
                idx = perm[start : start + self.batch_size]
                xb, yb = X_tr_t[idx], y_tr_t[idx]
                optimizer.zero_grad()
                loss = criterion(self.model(xb), yb)
                loss.backward()
                optimizer.step()
                tot_loss += float(loss.item()) * len(xb)
            scheduler.step()

            self.model.eval()
            with torch.no_grad():
                val_logits = self.model(X_va_t)
                val_loss = float(criterion(val_logits, y_va_t).item())
                val_acc = float((val_logits.argmax(dim=1) == y_va_t).float().mean().item())

            self.history_["train_loss"].append(tot_loss / max(n_tr, 1))
            self.history_["val_loss"].append(val_loss)
            self.history_["val_acc"].append(val_acc)

            if val_loss < best_loss - 1e-4:
                best_loss = val_loss
                best_state = copy.deepcopy(self.model.state_dict())
                wait = 0
            else:
                wait += 1
                if wait >= self.patience:
                    break

        self.model.load_state_dict(best_state)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        probs = []
        with torch.no_grad():
            for start in range(0, len(X), 1024):
                xb = torch.tensor(X[start : start + 1024], dtype=torch.float32, device=self.device)
                probs.append(torch.softmax(self.model(xb), dim=1).cpu().numpy())
        return np.vstack(probs) if probs else np.empty((0, self.num_classes))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)
