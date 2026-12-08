using ForwardDiff
using LinearAlgebra
using Resonax
using Test

const _FF_SIGMA = 0.01
const _FF_SP = 1.94351
const _FF_PROTON = Particle("p", 1, 938.272, "1/2+")
const _FF_CARBON = Particle("12C", 6, 11177.9, "0+")
const _FF_O16 = Particle("16O", 8, 14895.79, "0+")
const _FF_PAIR = ChannelPair(_FF_PROTON, _FF_CARBON; threshold_mev = 0.0, channel_radius_fm = 3.6, separation_energy_mev = _FF_SP)
const _FF_CHANNELS = [
    ReactionChannel("s", _FF_PAIR, 0, "1/2"),
    ReactionChannel("p", _FF_PAIR, 1, "1/2"),
    ReactionChannel("d", _FF_PAIR, 2, "1/2"),
    ReactionChannel("f", _FF_PAIR, 3, "1/2"),
]

function _ff_compile(levels; energy_range_mev = nothing)
    rxn = Reaction(
        3.6,
        _FF_SP;
        channels = _FF_CHANNELS,
        levels = [Level(j, _FF_SP + e, Dict(k => Amplitude(v) for (k, v) in w)) for (j, e, w) in levels],
    )
    return compile_reaction(rxn; energy_range_mev = energy_range_mev)
end

const _FF_OVERLAPPING = [
    ("1/2+", 1.0, Dict("s" => 0.9)),
    ("1/2+", 1.25, Dict("s" => 0.8)),
    ("3/2-", 1.7, Dict("p" => 0.55)),
    ("5/2+", 1.42, Dict("d" => 0.12)),
    ("7/2-", 1.62, Dict("f" => 0.6)),
]

const _FF_DISTANT = vcat(_FF_OVERLAPPING, [("1/2+", 6.0, Dict("s" => 2.0)), ("3/2-", -0.3, Dict("p" => 0.3))])

function _ff_brute_force_fold(spec::ProblemSpec, params::Params, fold::AnalyticFold; exit_pair_index::Int = 1)
    formal = formal_params(spec, Resonax._primal_params(params))
    bstate = Resonax._build_broadened_state(spec, formal, fold)
    poles, _ = Resonax._find_poles(spec, bstate.formal_primal, bstate.half_widths, fold)

    lo = minimum(fold.energies_mev) - 8.0 * _FF_SIGMA
    hi = maximum(fold.energies_mev) + 8.0 * _FF_SIGMA
    step0 = _FF_SIGMA / 6.0
    edges = collect(lo:step0:(hi + step0))
    for pole in poles
        im_p = max(-imag(pole), 1.0e-12)
        for p_k in range(-1.3, 12.0; length = 400)
            st = im_p * (10.0^p_k)
            st < (hi - lo) || continue
            push!(edges, real(pole) + st, real(pole) - st)
        end
        push!(edges, real(pole))
    end
    edges = sort!(unique(clamp.(edges, lo, hi)))
    dedup = Float64[edges[1]]
    for i in 2:length(edges)
        edges[i] - dedup[end] > 1.0e-14 && push!(dedup, edges[i])
    end

    x_gl, w_gl = gauss_legendre(10)
    e_nodes = Float64[]
    w_nodes = Float64[]
    for k in 1:(length(dedup) - 1)
        a, b = dedup[k], dedup[k + 1]
        m = 0.5 * (a + b)
        h = 0.5 * (b - a)
        for q in 1:10
            push!(e_nodes, m + h * x_gl[q])
            push!(w_nodes, h * w_gl[q])
        end
    end

    c_nodes = ComplexF64.(e_nodes)
    vals = real.(Resonax._cross_section_complex(spec, formal, bstate, fold, c_nodes, e_nodes, exit_pair_index))

    out = Vector{Float64}(undef, length(fold.energies_mev))
    for (i, e) in enumerate(fold.energies_mev)
        col = view(vals, :, fold.angle_index[i])
        k_w = Float64[w_nodes[m] * exp(-0.5 * ((e_nodes[m] - e) / _FF_SIGMA)^2) for m in eachindex(e_nodes)]
        out[i] = dot(k_w, col) / sum(k_w)
    end
    return out
end

@testset "Forward pass, batches, windows, and analytic fold identities" begin
    @testset "Route A vs production Route B forward cross section identity" begin
        spec, params = _ff_compile(_FF_OVERLAPPING; energy_range_mev = (0.5, 2.5))
        e_cm = 1.35
        thetas_deg = collect(range(20.0, 165.0; length = 15))
        sigma_b = Float64[forward(spec, params, e_cm, th; unit = :fm2) for th in thetas_deg]

        # Build Route A prediction from exact transition U-elements and k, eta.
        brune_states = Resonax._build_brune_states(spec, params)
        st = Resonax._forward_energy_state(spec, params, brune_states, e_cm)
        p_pair = spec.pairs[1]
        p_spec = ParticlePairSpec(
            ParticleSpec("p", p_pair.charge_product, 938.272, p_pair.twice_spin_proj, POSITIVE),
            ParticleSpec("12C", 1, 11177.9, p_pair.twice_spin_target, POSITIVE),
            0.0,
        )
        sec_jpi = [SpinParity(s.twice_j, s.parity == 1 ? POSITIVE : NEGATIVE) for s in spec.sectors]
        tbl = build_angular_coupling_table(p_spec, p_spec, sec_jpi; max_ell = 3)

        # Match each Route A transition index cleanly against spec.transitions.
        tr_map = Dict{Tuple{Int, Int, Int, Int, Int}, Int}()
        pv, sv, cv, spv = evaluate_coulomb_expansion(spec.coulomb_expansions[1], e_cm)
        u_flat = ComplexF64[]
        for (s_idx, (sec_s, sec_p)) in enumerate(zip(spec.sectors, params.sectors))
            nc = length(sec_s.ells)
            u_s = collision_matrix(
                sec_p.energies_mev .- _FF_SP,
                sec_p.gammas,
                pv[sec_s.ells .+ 1],
                sv[sec_s.ells .+ 1],
                sec_s.boundary_conditions,
                e_cm;
                cos_phi = cv[sec_s.ells .+ 1],
                sin_phi = spv[sec_s.ells .+ 1],
            )
            for i in 1:nc, j in 1:nc
                push!(u_flat, u_s[i, j])
            end
        end
        for (k, tr) in enumerate(spec.transitions)
            key = (tr.twice_j, tr.twice_channel_spin_in, tr.ell_in, tr.twice_channel_spin_out, tr.ell_out)
            tr_map[key] = k
        end
        u_route_a = ComplexF64[
            let tj = tr.sector.twice_j
                u_flat[tr_map[(tj, tr.twice_channel_spin_in, tr.ell_in, tr.twice_channel_spin_out, tr.ell_out)]]
            end
                for tr in tbl.transitions
        ]
        tens = build_route_a_coupling_tensor(tbl, deg2rad.(thetas_deg))
        fn = nuclear_scattering_amplitude(tens, u_route_a, st.k_in; eta = st.eta_in)
        fc = coulomb_scattering_amplitude(st.k_in, st.eta_in, deg2rad.(thetas_deg))
        ftot = total_scattering_amplitude(fn, fc, tens.is_diagonal_projection)
        sigma_a = differential_cross_section(ftot, p_pair.twice_spin_proj, p_pair.twice_spin_target; unit = :fm2)
        @test isapprox(sigma_b, sigma_a; rtol = 1.0e-13, atol = 1.0e-14)
    end

    @testset "Angular acceptance window vs Gauss-Legendre quadrature and unfolded batch" begin
        spec, params = _ff_compile(_FF_OVERLAPPING; energy_range_mev = (0.5, 2.5))
        e_vec = [0.9, 1.35, 1.85]
        th0 = 120.0
        hw = 5.0
        acc = angular_acceptance(hw)
        vals_analytic = forward(spec, params, e_vec, th0; acceptance = acc, unit = :fm2)

        x_gl, w_gl = gauss_legendre(40)
        lo_t, hi_t = th0 - hw, th0 + hw
        m_t, h_t = 0.5 * (lo_t + hi_t), 0.5 * (hi_t - lo_t)
        thetas_q = [m_t + h_t * u for u in x_gl]
        norm_w = cos(deg2rad(lo_t)) - cos(deg2rad(hi_t))
        vals_quad = zeros(Float64, length(e_vec))
        for (ei, e) in enumerate(e_vec)
            num = sum(w_gl[q] * h_t * (pi / 180.0) * sin(deg2rad(thetas_q[q])) * forward(spec, params, e, thetas_q[q]; unit = :fm2) for q in 1:40)
            vals_quad[ei] = num / norm_w
        end
        @test isapprox(vals_analytic, vals_quad; rtol = 1.0e-12)

        # UnfoldedBatch parity with forward() across unique energies and windows.
        ds1 = Dataset([0.9, 1.35], [120.0, 120.0]; values = [0.0, 0.0], sigma = [1.0, 1.0], resolution = Resolution(angle_half_width_deg = hw), exit_pair = 1, label = "d1")
        ds2 = Dataset([1.35, 1.85], [120.0, 120.0]; values = [0.0, 0.0], sigma = [1.0, 1.0], resolution = Resolution(angle_half_width_deg = hw), exit_pair = 1, label = "d2")
        all_e = vcat(ds1.energies_mev, ds2.energies_mev)
        all_t = vcat(ds1.theta_deg, ds2.theta_deg)
        batch = UnfoldedBatch(all_e, [1, 1, 1, 1])
        batched = forward_unfolded_batch(spec, params, batch, all_t; acceptance = acc, unit = :fm2)
        pointwise = forward(spec, params, all_e, all_t; acceptance = acc, unit = :fm2)
        @test isapprox(batched, pointwise; rtol = 1.0e-14)
    end

    @testset "Analytic fold matches brute-force quadrature across overlapping and multi-pair regimes" begin
        pair2 = ChannelPair(_FF_PROTON, _FF_O16; threshold_mev = 2.05649, separation_energy_mev = 4.0, channel_radius_fm = 4.5)
        ch_2p = [
            ReactionChannel("a", _FF_PAIR, 0, "1/2"),
            ReactionChannel("b", pair2, 0, "1/2"),
        ]
        rxn_2p = Reaction(
            3.6,
            _FF_SP;
            channels = ch_2p,
            levels = [
                Level("1/2+", 4.35, Dict("a" => Amplitude(0.25), "b" => Amplitude(0.35))),
                Level("1/2+", 4.6, Dict("a" => Amplitude(0.3), "b" => Amplitude(-0.25))),
                Level("1/2+", 4.42, Dict("a" => Amplitude(0.03), "b" => Amplitude(0.04))),
            ],
        )
        spec_2p, par_2p = compile_reaction(rxn_2p)

        for (label, sp, pr, win, ep, expected_poles) in (
                ("overlapping", _ff_compile(_FF_OVERLAPPING)..., (0.65, 2.35), 1, 5),
                ("distant", _ff_compile(_FF_DISTANT)..., (0.65, 2.35), 1, 5),
                ("two_pairs_elastic", spec_2p, par_2p, (2.4, 3.5), 1, 3),
                ("two_pairs_reaction", spec_2p, par_2p, (2.4, 3.5), 2, 3),
            )
            e_q = collect(range(win[1], win[2]; length = 35))
            fold = build_analytic_fold(sp, e_q, 120.0, _FF_SIGMA)
            folded = forward_analytic_fold(sp, pr, fold; exit_pair_index = ep, unit = :fm2)
            ref = _ff_brute_force_fold(sp, pr, fold; exit_pair_index = ep)
            @test isapprox(folded, ref; rtol = 1.0e-9)
            diag = fold_diagnostics(sp, pr, fold; exit_pair_index = ep)
            @test diag.ok
            @test diag.poles_found == diag.poles_expected == expected_poles
        end

        # Correlated (E, theta) kernel equals weighted sum of individual row folds.
        spec_ov, par_ov = _ff_compile(_FF_OVERLAPPING)
        k_e = [1.38, 1.42, 1.45]
        k_fold = build_analytic_fold(spec_ov, k_e, 140.0, _FF_SIGMA; angle_sigma_deg = 2.0, correlation = -0.6)
        rows_fold = build_analytic_fold(spec_ov, k_fold.energies_mev, k_fold.theta_deg[k_fold.angle_index], k_fold.sigma_mev)
        at_rows = forward_analytic_fold(spec_ov, par_ov, rows_fold)
        n_pt, n_herm = size(k_fold.node_weight)
        expected_k = [
            sum(at_rows[(i - 1) * n_herm + j] * k_fold.node_weight[i, j] for j in 1:n_herm)
                for i in 1:n_pt
        ]
        @test isapprox(forward_analytic_fold(spec_ov, par_ov, k_fold), expected_k; rtol = 1.0e-10)
    end

    @testset "Internal charged and neutral thresholds and nested ForwardDiff HVP" begin
        # Internal charged threshold with narrow level right on threshold.
        pair2 = ChannelPair(_FF_PROTON, _FF_O16; threshold_mev = 2.05649, separation_energy_mev = 4.0, channel_radius_fm = 4.5)
        ch_2p = [ReactionChannel("a", _FF_PAIR, 0, "1/2"), ReactionChannel("b", pair2, 0, "1/2")]
        rxn_c = Reaction(
            3.6,
            _FF_SP;
            channels = ch_2p,
            levels = [
                Level("1/2+", _FF_SP + 1.75, Dict("a" => Amplitude(0.25), "b" => Amplitude(0.15))),
                Level("1/2+", _FF_SP + 2.05649, Dict("a" => Amplitude(0.02), "b" => Amplitude(0.05))),
                Level("1/2+", _FF_SP + 2.45, Dict("a" => Amplitude(0.3), "b" => Amplitude(-0.25))),
            ],
        )
        spec_c, par_c = compile_reaction(rxn_c; energy_range_mev = (1.3, 3.0))
        fold_c = build_analytic_fold(spec_c, collect(range(1.5, 2.8; length = 25)), 120.0, _FF_SIGMA)
        @test fold_c.piecewise_coulomb !== nothing
        @test length(fold_c.panel_slices) == 2

        el = forward_analytic_fold(spec_c, par_c, fold_c; exit_pair_index = 1, unit = :fm2)
        ref_el = _ff_brute_force_fold(spec_c, par_c, fold_c; exit_pair_index = 1)
        @test isapprox(el, ref_el; rtol = 1.0e-9)
        @test fold_diagnostics(spec_c, par_c, fold_c; exit_pair_index = 1).ok

        rx = forward_analytic_fold(spec_c, par_c, fold_c; exit_pair_index = 2, unit = :fm2)
        ref_rx = _ff_brute_force_fold(spec_c, par_c, fold_c; exit_pair_index = 2)
        @test isapprox(rx, ref_rx; rtol = 1.0e-9, atol = 1.0e-10 * maximum(abs, ref_rx))
        @test fold_diagnostics(spec_c, par_c, fold_c; exit_pair_index = 2).ok

        # Observed sector analytic fold + nested ForwardDiff.Dual{Dual{Float64}} HVP vs central FD.
        rxn_obs = Reaction(
            3.6,
            _FF_SP;
            channels = [_FF_CHANNELS[1], _FF_CHANNELS[3]],
            levels = [
                Level("1/2+", _FF_SP + 1.25, Dict("s" => Amplitude(0.45))),
                Level("5/2+", _FF_SP + 1.55, Dict("d" => Amplitude(0.08))),
            ],
            parameters = :observed,
        )
        spec_o, par_o0 = compile_reaction(rxn_obs; energy_range_mev = (0.8, 2.1))
        fold_o = build_analytic_fold(spec_o, collect(range(1.0, 1.9; length = 15)), 125.0, _FF_SIGMA)
        @test fold_diagnostics(spec_o, par_o0, fold_o).ok

        function eval_fold_obs(theta)
            T = eltype(theta)
            s1 = SectorParams{T}(T[theta[1]], reshape(T[theta[2]], 1, 1), T[], T[], true)
            s2 = SectorParams{T}(T[theta[3]], reshape(T[theta[4]], 1, 1), T[], T[], true)
            return sum(forward_analytic_fold(spec_o, Params{T}([s1, s2]), fold_o))
        end

        x0 = [
            par_o0.sectors[1].energies_mev[1], par_o0.sectors[1].gammas[1, 1],
            par_o0.sectors[2].energies_mev[1], par_o0.sectors[2].gammas[1, 1],
        ]
        v0 = [0.2, -0.3, 0.15, 0.25]
        grad_ad = ForwardDiff.gradient(eval_fold_obs, x0)
        t_d = ForwardDiff.Dual{Nothing}(0.0, 1.0)
        hvp_ad = [ForwardDiff.partials(g, 1) for g in ForwardDiff.gradient(eval_fold_obs, x0 .+ t_d .* v0)]
        eps_fd = 1.0e-6
        hvp_fd = (ForwardDiff.gradient(eval_fold_obs, x0 .+ eps_fd .* v0) .- ForwardDiff.gradient(eval_fold_obs, x0 .- eps_fd .* v0)) ./ (2.0 * eps_fd)
        @test all(isfinite, grad_ad)
        @test all(isfinite, hvp_ad)
        @test isapprox(hvp_ad, hvp_fd; rtol = 1.0e-5, atol = 1.0e-7)

        # Internal neutral s-wave threshold (Wigner cusp).
        neutron = Particle("n", 0, 939.565, "1/2+")
        n_pair = ChannelPair(neutron, _FF_CARBON; channel_radius_fm = 3.6, separation_energy_mev = _FF_SP + 1.5)
        rxn_n = Reaction(
            3.6,
            _FF_SP;
            channels = [
                ReactionChannel("p_s", _FF_PAIR, 0, "1/2"),
                ReactionChannel("p_d", _FF_PAIR, 2, "1/2"),
                ReactionChannel("n_s", n_pair, 0, "1/2"),
            ],
            levels = [
                Level("1/2+", _FF_SP + 1.75, Dict("p_s" => Amplitude(0.35), "n_s" => Amplitude(0.3))),
                Level("5/2+", _FF_SP + 1.25, Dict("p_d" => Amplitude(0.03))),
            ],
        )
        spec_n, par_n = compile_reaction(rxn_n; energy_range_mev = (0.8, 2.3))
        fold_n = build_analytic_fold(spec_n, collect(range(1.0, 2.0; length = 25)), 130.0, _FF_SIGMA)
        @test fold_n.piecewise_coulomb !== nothing
        @test fold_n.piecewise_coulomb.pair_is_neutral == [false, true]
        @test isapprox(
            forward_analytic_fold(spec_n, par_n, fold_n; unit = :fm2),
            _ff_brute_force_fold(spec_n, par_n, fold_n);
            rtol = 2.0e-3,
        )
        diag_n = fold_diagnostics(spec_n, par_n, fold_n)
        @test diag_n.ok
        @test diag_n.poles_found == diag_n.poles_expected == 2
    end
end
