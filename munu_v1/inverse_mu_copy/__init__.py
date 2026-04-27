from .config import InverseMuConfig
from .constants import DEVICE, DTYPE
from .forward import (
    build_rhs_sine,
    build_rhs_sine_ab,
    build_rhs_warped_power_sine,
    build_rhs_warped_power_sine_legacy,
    build_rhs_warped_sine,
    solve_forward_for_u,
    solve_forward_for_u_sine_ab,
    solve_forward_for_u_warped_power_sine,
    solve_forward_for_u_warped_power_sine_legacy,
    solve_forward_for_u_warped_sine,
)
from .inverse import evaluate_loss_for_mu_candidates, estimate_mu_by_grid_search, generate_synthetic_observation, generate_synthetic_observation_warped
from .losses import normalized_decay_terms, weighted_decay_loss
from .mittag_leffler import mittag_leffler_e11_neg_real_laplace
from .mittag_leffler_v2 import (
    fit_mittag_leffler_amplitude,
    mittag_leffler_eab_real,
    mittag_leffler_kernel_psi,
    mittag_leffler_mu_landscape_from_mode,
    mittag_leffler_mu_nu_landscape_from_mode,
)
from .operators import build_M, build_S, build_legendre_matrix, get_system_matrix, get_system_matrix_parametric, kron_along_batch
from .projection import (
    convection_diffusion_eigenbasis,
    compute_temporal_coeffs,
    compute_temporal_coeffs_gram,
    gauss_legendre_nodes_weights,
    project_to_cd_eigenmodes_from_samples,
    project_to_low_spatial_modes,
    rho_single_mu,
    weighted_time_fit_mode_for_lambdas,
)
from .quadrature import torch_gauss_jacobi
from .residual import estimate_mu_by_grid_search_residual, fit_coefficients_residual, residual_loss_for_mu_candidates
from .temporal_basis import j_caller, j_prime_caller, phi_caller, phi_double_prime_caller, phi_prime_caller, rho_caller
