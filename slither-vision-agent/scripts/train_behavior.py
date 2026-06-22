import sys
import os
import argparse

# Setup pathing
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import load_config
from src.learning.behavior_trainer import BehaviorTrainer
from src.utils.logging import setup_logging

def main():
    parser = argparse.ArgumentParser(description="Train Behavioral Cloning Model")
    parser.add_argument(
        "--config", 
        type=str, 
        default="config/default.yaml", 
        help="Path to configuration file"
    )
    parser.add_argument(
        "--epochs", 
        type=int, 
        default=50, 
        help="Maximum training epochs"
    )
    parser.add_argument(
        "--batch-size", 
        type=int, 
        default=64, 
        help="Training batch size"
    )
    parser.add_argument(
        "--patience", 
        type=int, 
        default=5, 
        help="Epochs validation patience for early stopping"
    )
    args = parser.parse_args()

    try:
        cfg = load_config(args.config)
    except Exception as e:
        print(f"Failed to load config: {e}")
        sys.exit(1)

    setup_logging("INFO")

    trainer = BehaviorTrainer(cfg)
    train_loss, val_loss = trainer.train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        patience=args.patience
    )
    
    print("\n==========================================")
    print("Behavioral Cloning Policy Training Summary:")
    print(f"  Final Train Loss:       {train_loss:.4f}")
    print(f"  Best Validation Loss:   {val_loss:.4f}")
    print("  Weights saved:          models/best_reward.pt")
    print("  Confusion matrix saved: models/confusion_matrix.txt")
    print("==========================================\n")

if __name__ == "__main__":
    main()
