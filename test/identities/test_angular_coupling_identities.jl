using Test
using Random
using Resonax

function _evaluate_route_a_b(
        table::AngularCouplingTable,
        t_amplitudes::Vector{ComplexF64},
        theta_values::AbstractVector{Float64},
        twice_spin_proj::Int,
        twice_spin_target::Int,
    )
    norm_factor = Float64((twice_spin_proj + 1) * (twice_spin_target + 1))
    sigma_a = Float64[]
    sigma_b = Float64[]

    for theta in theta_values
        f_dict = Dict{NTuple{4, Int}, ComplexF64}()
        for coeff in table.route_a_coefficients
            t_idx = coeff.transition_index
            tr = table.transitions[t_idx]
            key = (
                tr.twice_channel_spin_in,
                coeff.twice_m_s_in,
                tr.twice_channel_spin_out,
                coeff.twice_m_s_out,
            )
            y_val = spherical_harmonic_phi0(tr.ell_out, coeff.m_ell_out, theta)
            c_factor = ComplexF64(coeff.real_factor, coeff.imag_factor)
            f_dict[key] = get(f_dict, key, 0.0 + 0.0im) + c_factor * t_amplitudes[t_idx] * y_val
        end
        push!(sigma_a, sum(abs2, values(f_dict)) / norm_factor)

        val_b = 0.0
        cos_th = cos(theta)
        for l_rank in 0:table.max_l_rank
            b_l = 0.0
            for coeff in table.route_b_coefficients
                if coeff.l_rank == l_rank
                    t1 = coeff.transition_index_1
                    t2 = coeff.transition_index_2
                    b_l += coeff.coefficient * real(t_amplitudes[t1] * conj(t_amplitudes[t2]))
                end
            end
            val_b += b_l * legendre_p(l_rank, cos_th)
        end
        push!(sigma_b, val_b / norm_factor)
    end
    return sigma_a, sigma_b
end

@testset "Wigner symbols, Racah W, and Z-bar identities" begin
    @test clebsch_gordan_exact(1, 1, 2, 1, -1, 0) ≈ 1.0 / sqrt(2.0)
    @test clebsch_gordan_exact(1, 1, 0, 1, -1, 0) ≈ 1.0 / sqrt(2.0)
    @test clebsch_gordan_exact(1, 1, 0, -1, 1, 0) ≈ -1.0 / sqrt(2.0)
    @test clebsch_gordan_exact(1, 1, 2, 1, 1, 0) == 0.0

    # 3j / CG relation
    w3 = wigner_3j_exact(1, 1, 2, 1, -1, 0)
    cg = clebsch_gordan_exact(1, 1, 2, 1, -1, 0)
    @test w3 ≈ ((-1)^0) / sqrt(3.0) * cg

    # 6j / Racah W relation
    w = racah_w_exact(2, 1, 2, 1, 1, 0)
    sixj = wigner_6j_exact(2, 1, 1, 1, 2, 0)
    @test w ≈ (-1)^3 * sixj
    @test racah_w_exact(2, 2, 2, 2, 0, 2) ≈ -1.0 / 3.0

    # 9j exact checks: symmetry and degenerate 9j -> 6j limit
    n1 = wigner_9j_exact(2, 2, 4, 2, 2, 4, 2, 2, 4)
    n2 = wigner_9j_exact(2, 2, 2, 2, 2, 2, 4, 4, 4) # transpose equals original when rows/cols swap cleanly
    @test isapprox(n1, n2; atol = 1.0e-15)
    # {a, b, c; d, e, c; f, f, 0} = (-1)^(b+d+c+f) / sqrt((2c+1)(2f+1)) * {a, b, c; e, d, f}
    a, b, c, d, e, f = 2, 1, 3, 2, 1, 2
    n9_zero = wigner_9j_exact(a, b, c, d, e, c, f, f, 0)
    phase_9 = iseven((b + d + c + f) ÷ 2) ? 1.0 : -1.0
    expected_6 = phase_9 / sqrt((c + 1) * (f + 1)) * wigner_6j_exact(a, b, c, e, d, f)
    @test n9_zero ≈ expected_6 atol = 1.0e-14
    @test wigner_9j_exact(2, 2, 6, 2, 2, 2, 2, 2, 2) == 0.0

    # Huby Z-bar and Blatt-Biedenharn Z
    @test huby_z_bar_exact(0, 1, 0, 1, 1, 0) ≈ sqrt(2.0)
    @test huby_z_bar_exact(1, 1, 1, 1, 1, 0) ≈ sqrt(2.0)
    @test huby_z_bar_exact(1, 3, 1, 3, 1, 0) ≈ -2.0
    @test huby_z_bar_exact(0, 1, 1, 1, 1, 0) == 0.0
    @test blatt_biedenharn_z_exact(0, 1, 1, 1, 1, 0) == 0.0
    z12 = huby_z_bar_exact(1, 3, 2, 3, 1, 1)
    z21 = huby_z_bar_exact(2, 3, 1, 3, 1, 1)
    @test z12 ≈ z21
    @test blatt_biedenharn_z_exact(1, 3, 2, 3, 1, 1) ≈ -z12
end

@testset "Route A matches Route B across spins and reactions" begin
    p = ParticleSpec("p", 1, 938.272, 1, POSITIVE)
    c12 = ParticleSpec("12C", 6, 11177.9, 0, POSITIVE)
    n14 = ParticleSpec("14N", 7, 13043.8, 2, POSITIVE)
    alpha = ParticleSpec("alpha", 2, 3727.379, 0, POSITIVE)
    c12_2p = ParticleSpec("12C*", 6, 11182.3, 4, POSITIVE)

    # p + 12C
    pair_12c = ParticlePairSpec(p, c12, 0.0)
    secs_12c = [
        SpinParity(1, POSITIVE),
        SpinParity(1, NEGATIVE),
        SpinParity(3, NEGATIVE),
        SpinParity(5, POSITIVE),
    ]
    tbl_12c = build_angular_coupling_table(pair_12c, pair_12c, secs_12c; max_ell = 2)
    @test length(tbl_12c.transitions) == 4
    rng = MersenneTwister(42)
    t_12c = (2 .* rand(rng, 4) .- 1) .+ im .* (2 .* rand(rng, 4) .- 1)
    thetas = collect(range(0.05, pi - 0.05; length = 25))
    sa, sb = _evaluate_route_a_b(tbl_12c, t_12c, thetas, 1, 0)
    @test isapprox(sa, sb; rtol = 1.0e-13, atol = 1.0e-14)

    # p + 14N (non-zero target spin 1+)
    pair_14n = ParticlePairSpec(p, n14, 0.0)
    secs_14n = [SpinParity(1, NEGATIVE), SpinParity(3, NEGATIVE)]
    tbl_14n = build_angular_coupling_table(pair_14n, pair_14n, secs_14n; max_ell = 1)
    @test length(tbl_14n.transitions) == 8
    t_14n = (2 .* rand(rng, 8) .- 1) .+ im .* (2 .* rand(rng, 8) .- 1)
    sa_n, sb_n = _evaluate_route_a_b(tbl_14n, t_14n, collect(range(0.1, pi - 0.1; length = 20)), 1, 2)
    @test isapprox(sa_n, sb_n; rtol = 1.0e-13, atol = 1.0e-14)

    # Inelastic exit pair alpha + alpha -> alpha + 12C(2+)
    pair_aa = ParticlePairSpec(alpha, alpha, 0.0)
    pair_ac = ParticlePairSpec(alpha, c12_2p, 4.44)
    tbl_asym = build_angular_coupling_table(pair_aa, pair_ac, [SpinParity(4, POSITIVE)]; max_ell = 2)
    @test length(tbl_asym.transitions) == 2
    t_asym = [0.6 + 0.3im, -0.4 + 0.5im]
    sa_y, sb_y = _evaluate_route_a_b(tbl_asym, t_asym, collect(range(0.2, pi - 0.2; length = 15)), 0, 0)
    @test isapprox(sa_y, sb_y; rtol = 1.0e-13, atol = 1.0e-14)

    # Cross-parity mixed-ell inelastic p + 12C -> p' + 12C*(2+)
    pair_pc_in = ParticlePairSpec(p, c12, 0.0)
    pair_pc_out = ParticlePairSpec(p, c12_2p, 4.44)
    secs_inelastic = [SpinParity(3, NEGATIVE), SpinParity(5, POSITIVE)]
    tbl_inel = build_angular_coupling_table(pair_pc_in, pair_pc_out, secs_inelastic; max_ell = 2)
    t_inel = (2 .* rand(rng, length(tbl_inel.transitions)) .- 1) .+ im .* (2 .* rand(rng, length(tbl_inel.transitions)) .- 1)
    sa_x, sb_x = _evaluate_route_a_b(tbl_inel, t_inel, collect(range(0.15, pi - 0.15; length = 15)), 1, 0)
    @test isapprox(sa_x, sb_x; rtol = 1.0e-13, atol = 1.0e-14)

    # Pure s-wave isotropy
    tbl_iso = build_angular_coupling_table(pair_12c, pair_12c, [SpinParity(1, POSITIVE)]; max_ell = 0)
    sa_i, sb_i = _evaluate_route_a_b(tbl_iso, [0.5 + 0.8im], collect(range(0.0, pi; length = 20)), 1, 0)
    @test all(x -> isapprox(x, sa_i[1]; rtol = 1.0e-14, atol = 1.0e-15), sa_i)
    @test all(x -> isapprox(x, sb_i[1]; rtol = 1.0e-14, atol = 1.0e-15), sb_i)
end
