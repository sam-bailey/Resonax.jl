using Test
using LinearAlgebra
using Resonax

function _sample_12c_reaction(; parameters::Symbol = :formal)
    p = Particle("p", 1, 938.272, "1/2+")
    c12 = Particle("12C", 6, 11177.9, "0+")
    pair = ChannelPair(p, c12)
    ch0 = ReactionChannel("p0", pair, 0, "1/2")
    ch1 = ReactionChannel("p1", pair, 1, "1/2")
    lvls = [
        Level("1/2+", 2.364, Dict("p0" => Gamma(31.7))),
        Level("3/2-", 3.5032, Dict("p1" => Gamma(60.0))),
    ]
    return Reaction(3.6, 1.94351; channels = [ch0, ch1], levels = lvls, parameters = parameters)
end

@testset "Experiment quadrature and TTIK" begin
    gx, gw = gauss_legendre(10)
    @test sum(gw) ≈ 2.0
    @test abs(sum(gw .* gx .^ 3)) < 1.0e-15
    @test sum(gw .* gx .^ 4) ≈ 2.0 / 5.0

    hx, hw = gauss_hermite_prob(6)
    @test sum(hw) ≈ 1.0
    @test sum(hw .* hx .^ 2) ≈ 1.0
    @test sum(hw .* hx .^ 4) ≈ 3.0

    ec = energy_convolution(0.05; n_points = 8)
    @test sum(ec.weight .* ec.delta_energy_mev .^ 2) ≈ 0.0025 rtol = 1.0e-10
    @test energy_convolution(0.0).delta_energy_mev == [0.0]

    k0 = resolution_kernel_2d(0.03, 2.0, 0.0; n_points = 5)
    ne = energy_convolution(0.03; n_points = 5)
    nt = energy_convolution(2.0; n_points = 5)
    @test k0.delta_energy_mev ≈ repeat(ne.delta_energy_mev, inner = 5) atol = 1.0e-12
    @test k0.delta_theta_deg ≈ repeat(nt.delta_energy_mev, outer = 5) atol = 1.0e-12
    @test k0.weight ≈ repeat(ne.weight, inner = 5) .* repeat(nt.weight, outer = 5) atol = 1.0e-12

    k_pp = resolution_kernel_2d([0.0, 0.02], [0.0, 1.0], [0.0, -0.5]; n_points = 4)
    @test size(k_pp.delta_energy_mev) == (2, 16)
    @test k_pp.delta_energy_mev[1, :] == zeros(16)

    ttik = ttik_resolution([1.0, 2.0], [0.0, 20.0]; beam_mass_amu = 14.0, target_mass_amu = 4.0, theta_lab_sigma_deg = 1.5)
    @test ttik.correlation[1] == 0.0
    @test ttik.correlation[2] < 0.0
    @test ttik.theta_cm_deg == [180.0, 140.0]
end

@testset "Compile and Smoothness" begin
    rxn_f = _sample_12c_reaction(; parameters = :formal)
    spec_f, params_f = compile_reaction(rxn_f)
    @test length(spec_f.sectors) == 2
    @test length(spec_f.coulomb_expansions) == 1
    @test !isempty(spec_f.route_b_coefficients)

    rxn_o = _sample_12c_reaction(; parameters = :observed)
    spec_o, params_o = compile_reaction(rxn_o)
    @test spec_o.sectors[1].observed
    @test spec_o.level_expansions[1] !== nothing
    @test length(params_o.sectors[1].energies_mev) == 1

    ds = Dataset([0.4, 1.8], 90.0; values = [0.1, 0.2], sigma = [0.01, 0.01])
    rxn_bg = with_default_constraints(with_background(rxn_o, [ds]; order = :linear), [ds])
    spec_bg, _ = compile_reaction(rxn_bg; energy_range_mev = (0.3, 2.0))
    sm_specs, sm_arrays = build_background_smoothness(rxn_bg, spec_bg, (0.4, 1.8))
    @test length(sm_specs) == 3
    @test size(sm_arrays[1].l_minus_b, 1) >= 25
end

@testset "FoldSpec single-panel, correlated kernel, and multi-panel thresholds" begin
    rxn = _sample_12c_reaction()
    spec, params = compile_reaction(rxn; energy_range_mev = (0.3, 2.0))

    @test bernstein_parameter(0.5 * (2.2 * cis(0.4) + cis(-0.4) / 2.2)) ≈ 2.2 rtol = 1.0e-13

    fold = build_analytic_fold(spec, [0.6, 0.7, 0.8], [90.0, 100.0, 90.0], 0.01)
    @test fold.theta_deg == [90.0, 100.0]
    @test fold.angle_index == [1, 2, 1]
    @test size(fold.coulomb_coefficients, 4) == 1
    # Fold weights integrate polynomials up to degree 4 exactly
    deg = length(fold.node_energies_mev) - 1
    mid = 0.5 * (fold.window_mev[1] + fold.window_mev[2])
    half = 0.5 * (fold.window_mev[2] - fold.window_mev[1])
    x_nodes = (fold.node_energies_mev .- mid) ./ half
    x_q = (fold.energies_mev .- mid) ./ half
    s_q = fold.sigma_mev ./ half
    @test fold.fold_weights * (x_nodes .^ 2) ≈ x_q .^ 2 .+ s_q .^ 2 atol = 2.0e-14

    # Correlated kernel angle reflection and weights
    fk = build_analytic_fold(
        spec,
        [0.6, 0.7],
        [140.0, 178.0],
        [0.01, 0.02];
        angle_sigma_deg = 2.0,
        correlation = [-0.5, 0.0],
        options = AnalyticFoldOptions(; kernel_angle_points = 5),
    )
    @test all(<=(180.0), fk.theta_deg)
    @test size(fk.node_weight) == (2, 5)

    # Multi-pair: Z1*Z2 = 3 charged internal threshold and Z1*Z2 = 0 neutral threshold
    p = Particle("p", 1, 938.272, "1/2+")
    n = Particle("n", 0, 939.565, "1/2+")
    li6 = Particle("6Li", 3, 5601.5, "0+")
    c12 = Particle("12C", 6, 11177.9, "0+")
    pair_in = ChannelPair(p, c12; channel_radius_fm = 3.6, separation_energy_mev = 2.0)
    pair_li6 = ChannelPair(p, li6; channel_radius_fm = 4.0, separation_energy_mev = 3.5)
    pair_n = ChannelPair(n, c12; channel_radius_fm = 3.6, separation_energy_mev = 3.5)
    pair_pp = ChannelPair(p, p; channel_radius_fm = 3.0, separation_energy_mev = 3.5)

    rxn_li = Reaction(
        3.6,
        2.0;
        channels = [ReactionChannel("a", pair_in, 0, "1/2"), ReactionChannel("b", pair_li6, 0, "1/2")],
        levels = [Level("1/2+", 3.2, Dict("a" => Amplitude(0.3), "b" => Amplitude(0.2)))],
    )
    spec_li, _ = compile_reaction(rxn_li; energy_range_mev = (0.8, 3.0))
    fold_li = build_analytic_fold(
        spec_li,
        [1.0, 1.5, 2.0, 2.5, 2.2],
        [90.0, 90.0, 90.0, 90.0, 120.0],
        0.01;
        exit_pair_index = [1, 1, 1, 1, 2],
    )
    @test fold_li.piecewise_coulomb !== nothing
    @test length(fold_li.panel_slices) == 2
    @test fold_li.exit_pairs == [1, 2]
    @test fold_li.exit_angle_slices == [1:1, 2:2]

    rxn_n = Reaction(
        3.6,
        2.0;
        channels = [ReactionChannel("a", pair_in, 0, "1/2"), ReactionChannel("b", pair_n, 0, "1/2")],
        levels = [Level("1/2+", 3.2, Dict("a" => Amplitude(0.3), "b" => Amplitude(0.2)))],
    )
    spec_n, _ = compile_reaction(rxn_n; energy_range_mev = (0.8, 3.0))
    fold_n = build_analytic_fold(spec_n, collect(range(1.0, 2.2; length = 5)), 90.0, 0.01)
    @test fold_n.piecewise_coulomb !== nothing
    @test fold_n.piecewise_coulomb.pair_is_neutral == [false, true]
    @test length(fold_n.panel_slices) == 2

    # Ultra-low barrier Z1*Z2=1 rejects cleanly
    rxn_pp = Reaction(
        3.6,
        2.0;
        channels = [ReactionChannel("a", pair_in, 0, "1/2"), ReactionChannel("b", pair_pp, 0, "0")],
        levels = [Level("1/2+", 3.2, Dict("a" => Amplitude(0.3)))],
    )
    spec_pp, _ = compile_reaction(rxn_pp; energy_range_mev = (0.8, 3.0))
    @test_throws ArgumentError build_analytic_fold(spec_pp, collect(range(1.0, 2.8; length = 5)), 90.0, 0.01)

    @test merge_energy_range(spec, ([0.4, 1.8], [0.01, 0.01]), ([0.6, 1.8], [0.01, 0.01]))
    @test !merge_energy_range(spec, ([0.4, 0.8], [0.01, 0.01]), ([0.9, 1.8], [0.01, 0.01]))

    # prune_fixed_levels with fixed far level
    far_rxn = Reaction(
        3.6,
        1.94351;
        channels = [ReactionChannel("p0", pair_in, 0, "1/2")],
        levels = [Level("1/2+", 20.0, Dict("p0" => Amplitude(0.1)); fixed = true)],
    )
    spec_far, p_far = compile_reaction(far_rxn; energy_range_mev = (0.4, 1.8))
    free_zero = Params([SectorParams([0.0], zeros(1, 1), Float64[], Float64[], false)])
    pruned = prune_fixed_levels(spec_far, build_analytic_fold(spec_far, [0.8, 1.2], 90.0, 0.01), p_far, free_zero)
    @test pruned.searched == [false]
    @test pruned.n_circles == 0
end
