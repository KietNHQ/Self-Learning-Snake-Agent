import os
import logging
from typing import Dict, Any, Tuple
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import numpy as np

from src.config import AgentConfig
from src.learning.network import PolicyNetwork
from src.learning.behavior_dataset import BehavioralDataset
from src.learning.checkpoint import save_checkpoint
from src.utils.paths import get_absolute_path

logger = logging.getLogger("behavior_trainer")

class BehaviorTrainer:
    def __init__(self, cfg: AgentConfig, validation_split: float = 0.2):
        self.cfg = cfg
        self.validation_split = validation_split
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # We deduce state dim from rays
        self.state_dim = cfg.vision.rays * 3 + 6
        self.action_dim = 9

        self.model = PolicyNetwork(
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            hidden_sizes=cfg.network.hidden_sizes,
            dropout=0.1
        ).to(self.device)

        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        self.criterion = nn.CrossEntropyLoss()

    def train(self, epochs: int = 50, batch_size: int = 64, patience: int = 5) -> Tuple[float, float]:
        """
        Trains the behavioral cloning network.
        Returns:
            Tuple of (best_train_loss, best_val_loss)
        """
        # Load dataset
        dataset = BehavioralDataset()
        if len(dataset) == 0:
            logger.error("Cannot train: behavioral dataset contains 0 samples.")
            return 0.0, 0.0

        # Train/Val Split
        val_len = int(len(dataset) * self.validation_split)
        train_len = len(dataset) - val_len
        
        train_dataset, val_dataset = random_split(
            dataset, [train_len, val_len], 
            generator=torch.Generator().manual_seed(self.cfg.app.random_seed)
        )

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        logger.info(f"Starting Behavioral Cloning: {train_len} train steps, {val_len} validation steps.")

        best_val_loss = float("inf")
        best_epoch = 0
        epochs_no_improve = 0

        for epoch in range(epochs):
            # Training phase
            self.model.train()
            train_losses = []
            for states, targets in train_loader:
                states, targets = states.to(self.device), targets.to(self.device)
                
                self.optimizer.zero_grad()
                outputs = self.model(states)
                loss = self.criterion(outputs, targets)
                loss.backward()
                self.optimizer.step()
                
                train_losses.append(loss.item())

            mean_train_loss = float(np.mean(train_losses))

            # Validation phase
            self.model.eval()
            val_losses = []
            with torch.no_grad():
                for states, targets in val_loader:
                    states, targets = states.to(self.device), targets.to(self.device)
                    outputs = self.model(states)
                    loss = self.criterion(outputs, targets)
                    val_losses.append(loss.item())

            mean_val_loss = float(np.mean(val_losses))
            logger.info(f"Epoch {epoch+1:02d}/{epochs} - Train Loss: {mean_train_loss:.4f} | Val Loss: {mean_val_loss:.4f}")

            # Early stopping check
            if mean_val_loss < best_val_loss:
                best_val_loss = mean_val_loss
                best_epoch = epoch
                epochs_no_improve = 0
                
                # Save best checkpoint
                metrics = {"train_loss": mean_train_loss, "val_loss": mean_val_loss}
                save_checkpoint(
                    model=self.model,
                    optimizer=self.optimizer,
                    epoch_or_episode=epoch + 1,
                    metrics=metrics,
                    checkpoint_type="best_reward",  # Re-use best_reward file slot for highest accuracy
                    model_dir="models"
                )
            else:
                epochs_no_improve += 1

            if epochs_no_improve >= patience:
                logger.warning(f"Early stopping triggered at epoch {epoch+1}. Best validation loss: {best_val_loss:.4f}")
                break

        # Compute Confusion Matrix on validation set
        self.compute_and_save_confusion_matrix(val_loader)
        
        return mean_train_loss, best_val_loss

    def compute_and_save_confusion_matrix(self, val_loader: DataLoader) -> None:
        """Computes confusion matrix and writes results to file."""
        self.model.eval()
        all_preds = []
        all_targets = []
        
        with torch.no_grad():
            for states, targets in val_loader:
                states = states.to(self.device)
                outputs = self.model(states)
                preds = torch.argmax(outputs, dim=1).cpu().numpy()
                
                all_preds.extend(preds)
                all_targets.extend(targets.numpy())

        matrix = np.zeros((self.action_dim, self.action_dim), dtype=int)
        for t, p in zip(all_targets, all_preds):
            matrix[t, p] += 1

        # Format and save text summary
        matrix_str = "Confusion Matrix (Row = True Action, Col = Predicted Action):\n\n"
        # Print column headers
        matrix_str += "     " + " ".join(f"Col{i}" for i in range(self.action_dim)) + "\n"
        for i in range(self.action_dim):
            matrix_str += f"Row{i} " + " ".join(f"{matrix[i, j]:4d}" for j in range(self.action_dim)) + "\n"
            
        logger.info(f"\n{matrix_str}")

        dest_path = get_absolute_path("models", "confusion_matrix.txt")
        try:
            with open(dest_path, "w", encoding="utf-8") as f:
                f.write(matrix_str)
            logger.info(f"Confusion matrix written to: {dest_path}")
        except Exception as e:
            logger.error(f"Failed to write confusion matrix: {e}")
