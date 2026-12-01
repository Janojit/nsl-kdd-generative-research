"""Train Conditional GAN model.

Run via:
    uv run python -m src.training.train_gan
"""

from src.models.gan import ConditionalGAN
from src.training.trainer import prepare_training_context, save_loss_plot
from src.utils.logger import get_logger

logger = get_logger(__name__)


def main(seed_override: int | None = None) -> ConditionalGAN:
    ctx = prepare_training_context(seed_override=seed_override)
    profile_name = ctx["profile_name"]
    profile = ctx["profile"]
    m_cfg = ctx["models_cfg"]["models"]["gan"][profile_name]
    opt_cfg = ctx["train_cfg"]["optimizers"]["gan"]
    prep = ctx["preprocessor"]

    model = ConditionalGAN(
        x_dim=prep.x_dim,
        w_num_dim=prep.w_num_dim,
        w_bin_dim=prep.w_bin_dim,
        noise_dim=m_cfg["noise_dim"],
        generator_dims=m_cfg["generator_dims"],
        discriminator_dims=m_cfg["discriminator_dims"],
        dropout=m_cfg["dropout"],
        lr_g=opt_cfg["lr_g"],
        lr_d=opt_cfg["lr_d"],
        betas=tuple(opt_cfg["betas"]),
        label_smoothing=opt_cfg["label_smoothing"],
        feature_matching_weight=opt_cfg["feature_matching_weight"],
        epochs=profile["epochs"],
        grad_clip=profile["gradient_clip_norm"],
        device=ctx["device"],
    )
    history = model.train(ctx["train_loader"], ctx["val_loader"])
    ckpt = model.save(ctx["checkpoints_dir"] / "gan")
    save_loss_plot(
        {"d_loss": history["d_loss"], "g_loss": history["g_loss"]},
        "Conditional GAN Losses",
        ctx["experiments_dir"] / "plots" / "gan_loss.png",
    )
    logger.info("Saved CGAN checkpoint to %s (time=%.2fs)", ckpt, model.training_time)
    return model


if __name__ == "__main__":
    main()
