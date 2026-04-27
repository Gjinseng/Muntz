import math
import sys
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
_PARENT_DIR = _THIS_DIR.parent

try:
    from .mu_Cholesky import (
        MuCholeskyConfig,
        MuCholeskyDataConfig,
        MuCholeskyTrainConfig,
    )
except ImportError:
    if str(_THIS_DIR) not in sys.path:
        sys.path.insert(0, str(_THIS_DIR))
    if str(_PARENT_DIR) not in sys.path:
        sys.path.append(str(_PARENT_DIR))
    from mu_Cholesky import (
        MuCholeskyConfig,
        MuCholeskyDataConfig,
        MuCholeskyTrainConfig,
    )

try:
    from .. import inverse_mu_copy as inv
    from ..step3_mu_guesser import MuGuessConfig
except ImportError:
    if str(_PARENT_DIR) not in sys.path:
        sys.path.insert(0, str(_PARENT_DIR))
    import inverse_mu_copy as inv
    from step3_mu_guesser import MuGuessConfig

try:
    from ..rhs_optimizing_guess import RHSGuessConfig
except ImportError:
    from rhs_optimizing_guess import RHSGuessConfig


def get_config() -> MuCholeskyConfig:
    return MuCholeskyConfig(
        cfg_inv=inv.InverseMuConfig(
            N_t=20,
            N_x=24,
            M_quad_t=512,
            M_quad_x=512,
            t_num=100,
            t_grid_kind="log",
            t_grid_min=1e-4,
            x_num=20,
            M_modes=4,
            N_proj=4,
        ),
        data_cfg=MuCholeskyDataConfig(
            mode_numbers_mu=(1, 2, 3, 4, 5),
            mode_numbers_rhs=(1, 2, 3, 4, 5, 6, 7, 8, 9, 10),
            mu_true_min=0.3,
            mu_true_max=0.9,
            nu_true_min=0.1,
            nu_true_max=0.6,
            omega_true_min=0.3,
            omega_true_max=2.0 * math.pi,
            kappa_true_min=0.3,
            kappa_true_max=2.0 * math.pi,
            train_samples=2048,
            eval_samples=256,
            obs_noise_rms_rel=0.05,
        ),
        mu_cfg=MuGuessConfig(
            optimizer="grid",
            mu_finder="mittag_curve_fit",
            mu_min=0.3,
            mu_max=0.9,
            grid_points=101,
            nu_min=0.1,
            nu_max=0.6,
            nu_grid_points=101,
            mu_init=0.55,
            nu_init=0.25,
            steps=200,
            lr=1e-2,
            use_cosine_lr=True,
            cosine_eta_min=1e-3,
            weight_power=1.0,
            t_eps=0.2,
            denom_eps=1e-12,
            ml_eval_method="opc",
            ml_laplace_quad=12,
            normalize_mode_losses=False,
            mode_loss_eps=1e-12,
            apply_temporal_smoothing=False,
            smoothing_lambda_tilde=0.5,
            smoothing_resample_uniform=True,
            mode_weight=0.0,
        ),
        rhs_cfg=RHSGuessConfig(
            omega_min=0.3,
            omega_max=2.0 * math.pi,
            kappa_min=0.3,
            kappa_max=2.0 * math.pi,
            coarse_omega_points=41,
            coarse_kappa_points=41,
            local_omega_points=31,
            local_kappa_points=31,
            local_window_fraction=0.2,
            grid_chunk=256,
        ),
        train_cfg=MuCholeskyTrainConfig(
            batch_size=512,
            epochs=5000,
            lr=1e-3,
            weight_decay=0.0,
            use_cosine_lr=True,
            cosine_eta_min=5e-5,
            val_fraction=0.1,
            hidden_dim=256,
            depth=3,
            relative_eps=1e-8,
            lambda_omega=4.0,
            normalize_modes=False,
            normalize_eps=1e-12,
            train_input_noise_ratio=0.0,
        ),
        seed=2026,
        out_dir="mu_compact/cache",
        cache_path="mu_compact/cache/mu_cholesky_cache_128_3.pt",
        model_bundle_path="mu_compact/cache/mu_cholesky_model_bundle_128_3.pt",
        use_cache=True,
        rebuild_cache=False,
        save_outputs=True,
        show_plots=False,
        progress_every=32,
        train_log_every=20,
    )
