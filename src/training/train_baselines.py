"""Train baselines on the Phase 2 holdouts."""

from src.inference.predict import POINT_MODELS
from src.training.train_all import main as train_models


def main() -> None:
    train_models(["baseline_empirical", *POINT_MODELS])


if __name__ == "__main__":
    main()
