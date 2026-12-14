"""
Differentiable R-matrix analysis of nuclear cross sections in Julia.

`Resonax` computes, fits, and explores nuclear reaction level schemes with
analytic resolution folds, rational Brune evaluation, and ForwardDiff derivatives.
"""
module Resonax

using Arblib
using DiffResults
using ForwardDiff
using JSON
using LinearAlgebra
using PrecompileTools
using SparseArrays
using SpecialFunctions
using StaticArrays
using WignerSymbols

include("Threading.jl")
include("Units.jl")
include("Conventions.jl")
include("spec/Quantum.jl")
include("spec/Channels.jl")
include("Data.jl")
include("Types.jl")
include("spec/Coupling.jl")
include("spec/Coulomb.jl")
include("spec/Experiment.jl")
include("spec/Compile.jl")
include("spec/FoldSpec.jl")
include("model/CoulombEval.jl")
include("model/Brune.jl")
include("model/RMatrix.jl")
include("model/Collision.jl")
include("model/Forward.jl")
include("model/AnalyticFold.jl")
include("Observed.jl")
include("Problem.jl")
include("optimize/SmallLinalg.jl")
include("optimize/ResponseAdjoint.jl")
include("optimize/SectorDerivatives.jl")
include("optimize/SmoothnessDerivatives.jl")
include("optimize/ActiveSet.jl")
include("optimize/SaddleFreeTR.jl")
include("optimize/LineSearch.jl")
include("optimize/Fit.jl")

export HBAR_C_MEV_FM,
    FINE_STRUCTURE_CONSTANT,
    KEV_TO_MEV,
    SQRT_KEV_TO_SQRT_MEV,
    FM2_TO_BARN,
    BARN_TO_FM2,
    FM2_TO_MILLIBARN,
    MILLIBARN_TO_FM2,
    AMPLITUDE_FORM,
    CG_PHASE_CONVENTION,
    PRIMARY_ANGULAR_REFERENCE,
    LEGENDRE_CROSSCHECK_REFERENCE,
    CHANNEL_SPIN_COUPLING_ORDER,
    Parity,
    NEGATIVE,
    POSITIVE,
    SpinParity,
    coupled_twice_j,
    channel_parity,
    is_allowed_channel,
    parse_jpi,
    format_jpi,
    ParticleSpec,
    ParticlePairSpec,
    reduced_mass_mev_c2,
    ChannelSpec,
    ChannelClassification,
    OpenChannelCoordinates,
    ClosedChannelCoordinates,
    classify_channel_energies,
    open_channel_coordinates,
    closed_channel_coordinates,
    UNITS,
    Resolution,
    is_correlated_kernel,
    per_point,
    Dataset,
    n_points,
    has_values,
    Particle,
    ChannelPair,
    ReactionChannel,
    Gamma,
    Amplitude,
    Width,
    Level,
    spin_parity,
    is_fixed,
    Background,
    background_order,
    zero_background,
    Sector,
    BoundaryConditions,
    Reaction,
    entrance_pair,
    reaction_pairs,
    find_channel,
    effective_channel_radius,
    effective_separation_energy,
    wigner_limit,
    reaction_sectors,
    with_background,
    with_default_constraints,
    clebsch_gordan_exact,
    wigner_3j_exact,
    wigner_6j_exact,
    wigner_9j_exact,
    racah_w_exact,
    huby_z_bar_exact,
    blatt_biedenharn_z_exact,
    coulomb_functions,
    coulomb_functions_complex,
    whittaker_w_and_derivatives,
    closed_channel_shift_function,
    neutral_coulomb_l,
    CoulombGrid,
    generate_coulomb_grid,
    DEGREES,
    DEFAULT_TOLERANCE,
    DEFAULT_THRESHOLD_GAP_MEV,
    MAX_COULOMB_EXPONENT,
    CoulombExpansion,
    coulomb_values,
    build_coulomb_expansion,
    evaluate_coulomb_expansion,
    coulomb_relative_phase,
    gauss_legendre,
    gauss_hermite_prob,
    AngularAcceptance,
    angular_acceptance,
    check_acceptance_window,
    EnergyConvolution,
    energy_convolution,
    ResolutionKernel2D,
    resolution_kernel_2d,
    TTIKResolution,
    ttik_resolution,
    SLOPE_STEP_MEV,
    OBSERVED_ENERGY_REACH_MEV,
    PairSpec,
    SectorSpec,
    Transition,
    RouteBCoeff,
    CoulombExpansionSpec,
    ProblemSpec,
    SectorParams,
    Params,
    SectorSmoothnessSpec,
    SectorSmoothnessArrays,
    channel_shift,
    shift_and_slope,
    observed_amplitudes,
    compile_structure,
    with_coulomb_expansions,
    compile_reaction,
    default_energy_range,
    build_background_smoothness,
    POLE_ELLIPSE,
    MIN_THRESHOLD_SIGMAS,
    AnalyticFoldOptions,
    PiecewiseCoulomb,
    AnalyticFold,
    bernstein_parameter,
    build_analytic_fold,
    prune_fixed_levels,
    merge_energy_range,
    chebyshev_basis,
    evaluate_coulomb_shift_and_slope,
    neutral_pair_coulomb,
    brune_matrices,
    brune_effective_amplitudes,
    brune_log_det,
    BruneSectorState,
    brune_sector_state,
    brune_rmatrix_response,
    brune_to_formal,
    formal_params,
    select_rmatrix_route,
    unpack_r0,
    sector_background,
    level_matrix_route,
    channel_matrix_route,
    reduced_rmatrix_response,
    level_determinant_slope,
    channel_determinant_slope,
    log_determinant_slope,
    background_smoothness_penalty,
    collision_matrix,
    collision_matrix_observed,
    UnfoldedBatch,
    forward_unfolded_batch,
    forward,
    cross_section,
    FoldDiagnostics,
    fold_diagnostics,
    forward_analytic_fold,
    ObservedLevel,
    total_width_kev,
    shift_and_penetrability,
    brune_from_formal,
    observed_levels,
    to_formal,
    to_observed,
    FOLD_METHODS,
    Problem,
    Report,
    reduced_chi2,
    n_free,
    dof,
    params_at,
    chi2,
    value_and_gradient,
    residuals,
    predict,
    report,
    boundary_conditions,
    reaction_at,
    fit,
    FitResult

@setup_workload begin
    p1 = Particle("p", 1, 938.272)
    t1 = Particle("A", 6, 11174.86)
    p2 = Particle("a", 2, 3727.38)
    t2 = Particle("B", 5, 9324.44)
    pair1 = ChannelPair(p1, t1; threshold_mev = 0.0, channel_radius_fm = 4.5, separation_energy_mev = 1.944)
    pair2 = ChannelPair(p2, t2; threshold_mev = 0.0, channel_radius_fm = 4.5, separation_energy_mev = 1.944)
    ch1 = ReactionChannel("c1", pair1, 0, "0")
    ch2 = ReactionChannel("c2", pair2, 0, "0")
    rxn_f = Reaction(
        4.5,
        1.944;
        channels = [ch1, ch2],
        levels = [Level("0+", 4.5, Dict("c1" => Amplitude(0.3), "c2" => Amplitude(0.1)))],
        parameters = :formal,
        backgrounds = [Background("0+", ["c1", "c2"], [0.05 0.0; 0.0 0.05]; reference_energy_mev = 4.5)],
    )
    rxn_o = Reaction(
        4.5,
        1.944;
        channels = [ch1],
        levels = [Level("0+", 4.5, Dict("c1" => Amplitude(0.3)))],
        parameters = :observed,
    )
    e_grid = [2.2, 2.5, 2.8]
    th_grid = [90.0, 90.0, 90.0]
    sig_grid = [0.02, 0.02, 0.02]
    spec_f, par_f = compile_reaction(rxn_f; energy_range_mev = (2.0, 3.0))
    spec_o, par_o = compile_reaction(rxn_o; energy_range_mev = (2.0, 3.0))
    fold_f = build_analytic_fold(spec_f, e_grid, th_grid, sig_grid)
    fold_o = build_analytic_fold(spec_o, e_grid, th_grid, sig_grid)
    sm_s, sm_a = build_background_smoothness(rxn_f, spec_f, (2.0, 3.0))
    # Small fit problems: a formal sector with 6 free parameters and the analytic
    # fold, and an observed sector with 2 free parameters and unfolded data. They
    # compile `fit` with both ForwardDiff chunk sizes (4 and 8) of the sector maps.
    e_wl = [2.2, 2.35, 2.5, 2.65, 2.8]
    th_wl = fill(90.0, 5)
    ones_wl = fill(1.0, 5)
    sig_wl = fill(0.1, 5)
    d_fold = Dataset(e_wl, th_wl; values = ones_wl, sigma = sig_wl, resolution = Resolution(energy_sigma_mev = 0.01))
    d_a = Dataset(e_wl, th_wl; values = ones_wl, sigma = sig_wl)
    d_b = Dataset(e_wl, fill(120.0, 5); values = ones_wl, sigma = sig_wl)
    @compile_workload begin
        fit(Problem(rxn_f, [d_fold]); max_iterations = 20)
        fit(Problem(rxn_o, [d_a, d_b]); max_iterations = 20)
        forward(spec_f, par_f, e_grid, th_grid)
        forward(spec_o, par_o, e_grid, th_grid)
        forward_analytic_fold(spec_f, par_f, fold_f)
        forward_analytic_fold(spec_o, par_o, fold_o)
        background_smoothness_penalty(spec_f, par_f, sm_s, sm_a, 1.0)
        ForwardDiff.gradient(
            d -> sum(forward(spec_f, Params([SectorParams(par_f.sectors[1].energies_mev .+ d[1], par_f.sectors[1].gammas, par_f.sectors[1].r0_triu, par_f.sectors[1].r1_diag, false)]), e_grid, th_grid)),
            [0.0],
        )
        ForwardDiff.gradient(
            d -> sum(forward_analytic_fold(spec_o, Params([SectorParams(par_o.sectors[1].energies_mev .+ d[1], par_o.sectors[1].gammas, par_o.sectors[1].r0_triu, par_o.sectors[1].r1_diag, true)]), fold_o)),
            [0.0],
        )
    end
end

end
