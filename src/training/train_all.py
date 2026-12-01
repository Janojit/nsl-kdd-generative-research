"""Sequentially train all five conditional generative models.

Run via:
    uv run python -m src.training.train_all
"""

from src.training import (
    train_gan,
    train_stable_diffusion,
    train_unet_diffusion,
    train_vae,
    train_wgan,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


def main() -> None:
    logger.info("Starting sequential training of all 5 conditional generative models...")
    train_vae.main()
    train_gan.main()
    train_wgan.main()
    train_unet_diffusion.main()
    train_stable_diffusion.main()
    logger.info("All 5 conditional generative models finished training.")


if __name__ == "__main__":
    main()
