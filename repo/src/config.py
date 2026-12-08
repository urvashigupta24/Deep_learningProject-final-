"""Single place for the tuning budget and search ranges (equal for both methods)."""
import numpy as np

N_CONFIGS = 12            # tuning trials per method per data fraction
SEEDS = [0, 1, 2]
FRACTIONS = [0.1, 0.25, 1.0]
FT_EPOCHS = 15            # fixed epoch budget for fine-tuning
PROBE_STEPS = 300         # full-batch steps for the linear probe
BATCH_SIZE = 64
CONFIG_SEED = 1234        # seed for the random search itself

# (lr_low, lr_high, wd_low, wd_high); log-uniform. Both methods use AdamW.
RANGES = {
    "probe":    (1e-3, 1e-1, 1e-6, 1e1),
    "finetune": (1e-5, 1e-3, 1e-6, 1e-1),
}


def sample_configs(method, n=N_CONFIGS, seed=CONFIG_SEED):
    """Random-search configs. Same configs for every fraction and seed."""
    lr_lo, lr_hi, wd_lo, wd_hi = RANGES[method]
    rng = np.random.RandomState(seed)
    lrs = 10 ** rng.uniform(np.log10(lr_lo), np.log10(lr_hi), size=n)
    wds = 10 ** rng.uniform(np.log10(wd_lo), np.log10(wd_hi), size=n)
    return [{"lr": float(a), "wd": float(b)} for a, b in zip(lrs, wds)]
