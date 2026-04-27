from dataclasses import dataclass


@dataclass
class InverseMuConfig:
    N_t: int = 16
    N_x: int = 20
    M_quad_t: int = 48
    M_quad_x: int = 48
    t_num: int = 128
    t_grid_kind: str = "linear"  # {"linear", "log"}
    t_grid_min: float = 1e-6
    x_num: int = 128
    M_modes: int = 4
    N_proj: int = 16
    noise_std: float = 1e-3
