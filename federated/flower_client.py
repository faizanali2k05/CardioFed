"""
CardioFed - Flower Federated Client
====================================
Each client represents a simulated hospital node holding a Non-IID
partition of the heart disease dataset. Supports FedAvg and FedProx.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from collections import OrderedDict
import flwr as fl


class CardioFedClient(fl.client.NumPyClient):
    """Flower client wrapping a local Tabular Attention-ResNet."""

    def __init__(self, model, train_data, val_data, local_epochs: int = 3,
                 lr: float = 1e-3, weight_decay: float = 1e-4,
                 batch_size: int = 32, mu: float = 0.0):
        self.model = model
        self.local_epochs = local_epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.mu = mu  # FedProx proximal term; 0 = FedAvg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        X_train, y_train = train_data
        X_val, y_val = val_data
        self.train_loader = DataLoader(
            TensorDataset(torch.tensor(X_train), torch.tensor(y_train)),
            batch_size=batch_size, shuffle=True
        )
        self.val_loader = DataLoader(
            TensorDataset(torch.tensor(X_val), torch.tensor(y_val)),
            batch_size=batch_size
        )
        self.n_train = len(X_train)
        self.n_val = len(X_val)

    def get_parameters(self, config):
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]

    def set_parameters(self, parameters):
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = OrderedDict(
            {k: torch.tensor(v) for k, v in params_dict}
        )
        self.model.load_state_dict(state_dict, strict=True)

    def fit(self, parameters, config):
        self.set_parameters(parameters)

        # Save global parameters for FedProx proximal term
        global_params = [p.clone().detach() for p in self.model.parameters()]

        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr,
                                      weight_decay=self.weight_decay)

        self.model.train()
        for epoch in range(self.local_epochs):
            for xb, yb in self.train_loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                optimizer.zero_grad()
                logits = self.model(xb).squeeze(-1)
                loss = criterion(logits, yb)

                # FedProx: add proximal regularization
                if self.mu > 0:
                    prox_term = 0.0
                    for local_p, global_p in zip(self.model.parameters(),
                                                 global_params):
                        prox_term += ((local_p - global_p.to(self.device)) ** 2).sum()
                    loss += (self.mu / 2) * prox_term

                loss.backward()
                optimizer.step()

        return self.get_parameters(config={}), self.n_train, {}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        self.model.eval()
        criterion = nn.BCEWithLogitsLoss()
        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for xb, yb in self.val_loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                logits = self.model(xb).squeeze(-1)
                total_loss += criterion(logits, yb).item() * len(xb)
                preds = (torch.sigmoid(logits) > 0.5).float()
                correct += (preds == yb).sum().item()
                total += len(yb)

        avg_loss = total_loss / total
        accuracy = correct / total
        return avg_loss, total, {"accuracy": accuracy}
