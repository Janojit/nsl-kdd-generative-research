"""Train Conditional WGAN-GP model.

Run via:
    uv run python -m src.training.train_wgan
"""

from src.models.wgan import ConditionalWGANGP
from src.training.trainer import prepare_training_context, save_loss_plot
from src.utils.logger import get_logger

logger = get_logger(__name__)


def main(seed_override: int | None = None) -> ConditionalWGANGP:
    ctx = prepare_training_context(seed_override=seed_override)
    profile_name = ctx["profile_name"]
    profile = ctx["profile"]
    m_cfg = ctx["models_cfg"]["models"]["wgan"][profile_name]
    opt_cfg = ctx["train_cfg"]["optimizers"]["wgan"]
    prep = ctx["preprocessor"]

    model = ConditionalWGANGP(
        x_dim=prep.x_dim,
        w_num_dim=prep.w_num_dim,
        w_bin_dim=prep.w_bin_dim,
        noise_dim=m_cfg["noise_dim"],
        generator_dims=m_cfg["generator_dims"],
        critic_dims=m_cfg["critic_dims"],
        lr_g=opt_cfg["lr_g"],
        lr_c=opt_cfg["lr_c"],
        betas=tuple(opt_cfg["betas"]),
        critic_iterations=opt_cfg["critic_iterations"],
        gradient_penalty_weight=opt_cfg["gradient_penalty_weight"],
        epochs=profile["epochs"],
        device=ctx["device"],
    )
    history = model.train(ctx["train_loader"], ctx["val_loader"])
    ckpt = model.save(ctx["checkpoints_dir"] / "wgan")
    save_loss_plot(
        {
            "critic_loss": history["critic_loss"],
            "generator_loss": history["generator_loss"],
            "wasserstein_est": history["wasserstein_est"],
        },
        "Conditional WGAN-GP Training Dynamics",
        ctx["experiments_dir"] / "plots" / "wgan_loss.png",
    )
    logger.info("Saved WGAN-GP checkpoint to %s (time=%.2fs)", ckpt, model.training_time)
    return model


if __name__ == "__main__":
    main()
