"""Train stable_diffusion on the Phase 2 holdouts."""

from src.training.train_all import main as train_models


def main() -> None:
    train_models(["stable_diffusion"])


if __name__ == "__main__":
    main()
