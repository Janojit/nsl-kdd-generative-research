"""Train U-Net-based Conditional Tabular Diffusion model.

Run via:
    uv run python -m src.training.train_unet_diffusion
"""

from src.models.unet_diffusion import UNetConditionalDiffusion
from src.training.trainer import prepare_training_context, save_loss_plot
from src.utils.logger import get_logger

logger = get_logger(__name__)


def main(seed_override: int | None = None) -> UNetConditionalDiffusion:
    ctx = prepare_training_context(seed_override=seed_override)
    profile_name = ctx["profile_name"]
    profile = ctx["profile"]
    m_cfg = ctx["models_cfg"]["models"]["unet_diffusion"][profile_name]
    opt_cfg = ctx["train_cfg"]["optimizers"]["unet_diffusion"]
    prep = ctx["preprocessor"]

    model = UNetConditionalDiffusion(
        x_dim=prep.x_dim,
        w_num_dim=prep.w_num_dim,
        w_bin_dim=prep.w_bin_dim,
        num_timesteps=m_cfg["num_timesteps"],
        beta_schedule=m_cfg["beta_schedule"],
        beta_start=m_cfg["beta_start"],
        beta_end=m_cfg["beta_end"],
        time_embed_dim=m_cfg["time_embed_dim"],
        hidden_dims=m_cfg["hidden_dims"],
        dropout=m_cfg["dropout"],
        sampling_method=m_cfg["sampling_method"],
        ddim_steps=m_cfg["ddim_steps"],
        lr=opt_cfg["lr"],
        weight_decay=opt_cfg["weight_decay"],
        epochs=profile["epochs"],
        patience=profile["early_stopping_patience"],
        grad_clip=profile["gradient_clip_norm"],
        device=ctx["device"],
    )
    history = model.train(ctx["train_loader"], ctx["val_loader"])
    ckpt = model.save(ctx["checkpoints_dir"] / "unet_diffusion")
    save_loss_plot(
        {"train_loss": history["train_loss"], "val_loss": history["val_loss"]},
        "U-Net Conditional Diffusion Loss",
        ctx["experiments_dir"] / "plots" / "unet_diffusion_loss.png",
    )
    logger.info("Saved U-Net Diffusion checkpoint to %s (time=%.2fs)", ckpt, model.training_time)
    return model


if __name__ == "__main__":
    main()
