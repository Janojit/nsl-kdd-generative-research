"""Train Conditional VAE model.

Run via:
    uv run python -m src.training.train_vae
"""

from src.models.vae import ConditionalVAE
from src.training.trainer import prepare_training_context, save_loss_plot
from src.utils.logger import get_logger

logger = get_logger(__name__)


def main(seed_override: int | None = None) -> ConditionalVAE:
    ctx = prepare_training_context(seed_override=seed_override)
    profile_name = ctx["profile_name"]
    profile = ctx["profile"]
    m_cfg = ctx["models_cfg"]["models"]["vae"][profile_name]
    opt_cfg = ctx["train_cfg"]["optimizers"]["vae"]
    prep = ctx["preprocessor"]

    model = ConditionalVAE(
        x_dim=prep.x_dim,
        w_num_dim=prep.w_num_dim,
        w_bin_dim=prep.w_bin_dim,
        latent_dim=m_cfg["latent_dim"],
        encoder_dims=m_cfg["encoder_dims"],
        decoder_dims=m_cfg["decoder_dims"],
        dropout=m_cfg["dropout"],
        lr=opt_cfg["lr"],
        weight_decay=opt_cfg["weight_decay"],
        kl_weight=opt_cfg["kl_weight"],
        kl_annealing_epochs=opt_cfg["kl_annealing_epochs"],
        epochs=profile["epochs"],
        patience=profile["early_stopping_patience"],
        lr_patience=profile["lr_scheduler_patience"],
        lr_factor=profile["lr_scheduler_factor"],
        grad_clip=profile["gradient_clip_norm"],
        device=ctx["device"],
    )
    history = model.train(ctx["train_loader"], ctx["val_loader"])
    ckpt = model.save(ctx["checkpoints_dir"] / "vae")
    save_loss_plot(
        {"train_loss": history["train_loss"], "val_loss": history["val_loss"]},
        "Conditional VAE Training & Validation Loss",
        ctx["experiments_dir"] / "plots" / "vae_loss.png",
    )
    logger.info("Saved CVAE checkpoint to %s (time=%.2fs)", ckpt, model.training_time)
    return model


if __name__ == "__main__":
    main()
