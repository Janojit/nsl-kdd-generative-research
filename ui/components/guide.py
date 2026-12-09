"""Shared names and explanations for readers of the Phase 2 dashboard."""

FEATURE_NAMES = {
    "duration": "Connection duration",
    "protocol_type": "Protocol",
    "land": "Same source and destination flag",
    "wrong_fragment": "Wrong fragment count",
    "urgent": "Urgent packet count",
    "hot": "Hot-indicator count",
    "num_failed_logins": "Failed logins",
    "logged_in": "Logged-in flag",
    "num_compromised": "Compromised conditions",
    "root_shell": "Root shell flag",
    "su_attempted": "Recorded su attempt code",
    "num_root": "Root accesses",
    "num_file_creations": "File creations",
    "num_shells": "Shell prompts",
    "num_access_files": "Access-control file operations",
    "num_outbound_cmds": "Outbound commands",
    "is_host_login": "Host login flag",
    "is_guest_login": "Guest login flag",
    "count": "Recent connections to the same host",
    "srv_count": "Recent connections to the same service",
    "serror_rate": "Connection SYN error rate",
    "srv_serror_rate": "Service SYN error rate",
    "rerror_rate": "Connection rejection error rate",
    "srv_rerror_rate": "Service rejection error rate",
    "same_srv_rate": "Same-service rate",
    "diff_srv_rate": "Different-service rate",
    "srv_diff_host_rate": "Different-host rate for the same service",
    "dst_host_count": "Destination host connection count",
    "dst_host_srv_count": "Destination host service count",
    "dst_host_same_srv_rate": "Destination host same-service rate",
    "dst_host_diff_srv_rate": "Destination host different-service rate",
    "dst_host_same_src_port_rate": "Destination host same-source-port rate",
    "dst_host_srv_diff_host_rate": "Destination host service different-host rate",
    "dst_host_serror_rate": "Destination host SYN error rate",
    "dst_host_srv_serror_rate": "Destination host service SYN error rate",
    "dst_host_rerror_rate": "Destination host rejection error rate",
    "dst_host_srv_rerror_rate": "Destination host service rejection error rate",
}

INPUT_HELP = {
    "duration": "How long the connection lasted, in seconds.",
    "protocol_type": "The network protocol recorded for the connection.",
    "land": "Use 1 when the source and destination host and port are the same. Use 0 otherwise.",
    "wrong_fragment": "Number of malformed packet fragments recorded for the connection.",
    "urgent": "Number of urgent packets recorded for the connection.",
}

CLASS_NAMES = {"overall": "All connections", "normal": "Normal connections",
               "attack": "Attack connections", "class_balanced": "Normal and attack weighted equally"}
LABEL_NAMES = {0: "Normal", 1: "Attack"}

MODEL_HELP = {
    "vae": "Learns a compact representation of the measurements, then samples variations guided by the known inputs.",
    "gan": "Learns to generate measurements by training against a network that distinguishes real and generated examples.",
    "wgan": "Uses the same generator-versus-critic idea with a different training score.",
    "unet_diffusion": "Starts from random noise and refines all 32 measurements step by step using the known inputs.",
    "stable_diffusion": "Refines random noise in a compressed space, then converts the result into the 32 measurements.",
    "baseline_empirical": "Draws complete examples from training connections with the same known label.",
    "baseline_mean": "Gives one estimate for each measurement using training averages in the model’s units.",
    "baseline_median": "Gives one estimate for each measurement using training medians.",
    "baseline_random_forest": "Combines predictions from many decision trees into one estimate per measurement.",
    "baseline_mlp": "Uses a neural network to give one estimate per measurement.",
}

# Order determines the default metric for each scope.
METRICS = {
    "energy_score": ("Joint forecast error (energy score)",
                     "Scores the 32 measurements together, including their spread. Lower is better."),
    "crps_normalized": ("Single-measurement forecast error (scaled CRPS)",
                        "Scores how well the generated distribution accounts for the observed values. "
                        "Scaling makes different measurements comparable. Lower is better."),
    "crps": ("Single-measurement forecast error (CRPS)",
             "Scores the generated distribution against the observed value in the measurement’s own units. Lower is better."),
    "pit_ks": ("Rank balance (PIT KS)",
               "Measures the largest gap between observed ranks and an even distribution. Closer to zero is better."),
    "pit_w1": ("Rank balance (PIT Wasserstein distance)",
               "Measures the overall distance between observed ranks and an even distribution. Closer to zero is better."),
    "coverage90": ("90% interval coverage",
                   "Shows how often the real measurement fell inside the middle 90% of the generated values. "
                   "Read this alongside interval width, especially for counts and flags."),
    "width90_normalized": ("90% interval width (scaled)",
                           "Shows the spread of the middle 90% of generated values in training standard deviations. "
                           "Narrower intervals give more precise estimates when coverage is adequate."),
    "width90_mean": ("Average 90% interval width",
                     "Shows the average distance between the ends of the middle 90% interval, in the measurement’s own units."),
    "width90_median": ("Median 90% interval width",
                       "Shows the typical distance between the ends of the middle 90% interval, in the measurement’s own units."),
    "coverage90_abs_error": ("Distance from 90% coverage",
                             "Shows how far the measured coverage is from 90%. "
                             "Counts and flags can naturally exceed 90% when generated values tie."),
    "coverage90_error": ("Difference from 90% coverage",
                         "Positive values show overcoverage. Negative values show undercoverage."),
    "interval_score90_normalized": ("90% interval score (scaled)",
                                    "Penalizes wide intervals and intervals that miss the real value. "
                                    "Scaling makes measurements comparable. Lower is better."),
    "interval_score90": ("90% interval score",
                         "Penalizes wide intervals and intervals that miss the real value. Lower is better."),
    "brier": ("Binary chance error (Brier score)",
              "Measures the squared error of estimated chances for yes-or-no measurements. Lower is better."),
    "rmse": ("Root mean squared error (RMSE)",
             "Measures the error in each model’s single-number estimate, with extra weight on large misses. Lower is better."),
    "mae": ("Mean absolute error (MAE)",
            "Measures the average size of a miss in the single-number estimate. Lower is better."),
    "mse": ("Mean squared error (MSE)",
            "Measures the average squared miss in the single-number estimate. Lower is better."),
    "r2": ("Explained variation (R²)",
           "Compares the single-number estimates with a constant mean estimate. Higher is better. "
           "A negative value means the constant mean did better."),
    "marginal_ks": ("Pooled distribution gap (KS)",
                    "Compares the shapes of the observed and generated distributions after pooling connections. Lower is better."),
    "marginal_w1": ("Pooled distribution distance (Wasserstein)",
                    "Compares the pooled observed and generated distributions in the measurement’s own units. Lower is better."),
    "marginal_correlation_mae": ("Average gap in measurement correlations",
                                 "Compares how pairs of measurements rise or fall together in observed and generated data. Lower is better."),
    "marginal_actual_mean": ("Average observed value", "The mean of real values across the selected connections."),
    "marginal_generated_mean": ("Average generated value", "The mean of generated values across the selected connections."),
    "marginal_actual_variance": ("Observed variation", "How much the real values vary across the selected connections."),
    "marginal_generated_variance": ("Generated variation", "How much the generated values vary across the selected connections."),
}

PERCENT_METRICS = {"coverage90", "coverage90_error", "coverage90_abs_error"}


def feature_name(feature):
    return FEATURE_NAMES.get(feature, feature)


def split_name(split):
    return f"Test split {int(split.removeprefix('split_'))}"


def group_name(group):
    if group in CLASS_NAMES:
        return CLASS_NAMES[group]
    if "/" in group:
        label, condition = group.split("/", 1)
        return f"{CLASS_NAMES[label]} · {group_name(condition)}"
    field, value = group.split("=", 1)
    if field == "protocol":
        return f"{value.upper()} protocol"
    if value == "0":
        return "Zero-second connections"
    lower, upper = value.strip("([]").split(",")
    if upper == "inf":
        return f"Duration over {lower} seconds"
    return f"Duration over {lower} and up to {upper} seconds"
