"""Train wgan on the Phase 2 holdouts."""

from src.training.train_all import main as train_models


def main() -> None:
    train_models(["wgan"])


if __name__ == "__main__":
    main()
