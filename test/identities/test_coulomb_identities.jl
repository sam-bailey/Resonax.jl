using Test
using Resonax

const NORMAL_RHO = [0.5, 1.0, 5.0, 10.0, 20.0, 45.0, 60.0, 100.0]
const NORMAL_ETA = [0.0, 1.0, 3.0, 9.0, 20.0]
const SUB_COULOMB_RHO = [0.5, 1.0, 2.0, 3.0]
const SUB_COULOMB_ETA = [20.0, 30.0, 50.0]
const ELL_VALUES = [0, 1, 2, 5]

@testset "Open-channel Coulomb Wronskian identity" begin
    for rho in NORMAL_RHO, eta in NORMAL_ETA, ell in ELL_VALUES
        fc, gc, fcp, gcp = coulomb_functions(rho, eta, Float64(ell), 1)
        w = fcp[1] * gc[1] - fc[1] * gcp[1]
        @test w ≈ 1.0 rtol = 1.0e-12
    end
    for rho in SUB_COULOMB_RHO, eta in SUB_COULOMB_ETA, ell in ELL_VALUES
        fc, gc, fcp, gcp = coulomb_functions(rho, eta, Float64(ell), 1)
        w = fcp[1] * gc[1] - fc[1] * gcp[1]
        @test w ≈ 1.0 rtol = 1.0e-12
    end
    for rho in SUB_COULOMB_RHO, eta in SUB_COULOMB_ETA
        fc, gc, fcp, gcp = coulomb_functions(rho, eta, 0.0, 1)
        denom = fc[1]^2 + gc[1]^2
        p = rho / denom
        s = rho * (fc[1] * fcp[1] + gc[1] * gcp[1]) / denom
        @test abs(p) < 1.0e-3 * max(abs(s), 1.0)
    end
end

@testset "Complex Coulomb Wronskian identity" begin
    cases = [
        (8.4751695 - 0.28219245im, 3.3281266 + 0.11081456im, 5.0 + 0.0im),
        (4.914581 - 0.48663942im, 5.6899111 + 0.56341223im, 10.0 + 0.0im),
        (45.0 + 0.0im, 9.0 + 0.0im, 17.3083637 + 3.2538931im),
        (25.0 + 0.5im, 9.0 - 0.2im, 6.0 + 6.92820323im),
    ]
    for (z, eta, l) in cases
        f, g, fp, gp = coulomb_functions_complex(z, eta, l)
        @test fp * g - f * gp ≈ 1.0 + 0.0im rtol = 1.0e-12
    end
end

@testset "Whittaker defining ODE identity" begin
    for eta in (0.0, 1.0, 5.0, 20.0), ell in (0, 1, 2, 5), z in (0.1, 0.5, 2.0, 10.0, 30.0)
        k = -eta
        m = ell + 0.5
        w, _, wpp = whittaker_w_and_derivatives(z, k, m)
        residual = wpp + (-0.25 + k / z + (0.25 - m^2) / z^2) * w
        @test abs(residual / w) < 1.0e-12
    end
    # Neutral s-wave: S_0(kappa_rho, 0) = -kappa_rho
    for kr in (0.1, 1.0, 5.0, 20.0)
        @test closed_channel_shift_function(kr, 0.0, 0) ≈ -kr rtol = 1.0e-14 atol = 1.0e-14
    end
end

@testset "Coulomb grid and Chebyshev expansions" begin
    grid = generate_coulomb_grid([1.0, 5.0], [0.5, 3.0]; ell_min = 0, n_ell = 3)
    @test size(grid.p) == (2, 2, 3)
    @test all(>(0.0), grid.p)
    @test all(x -> abs(x - 1.0) < 1.0e-14, grid.cos_phi .^ 2 .+ grid.sin_phi .^ 2)

    charge, mass, radius = 6, 865.6125539320504, 3.6
    n_ell = 4
    held_out = 10.0 * DEFAULT_TOLERANCE

    exp_open = build_coulomb_expansion(charge, mass, radius, (0.05, 5.0), n_ell)
    e_open = [0.07, 0.19, 0.54, 1.21, 2.83, 4.71]
    p, s, cphi, sphi = evaluate_coulomb_expansion(exp_open, e_open)
    ref_open = coulomb_values(charge, mass, radius, e_open, n_ell)
    @test maximum(abs.(log.(transpose(p)) .- ref_open[:, :, 1])) < held_out
    s_err = abs.(transpose(s) .- ref_open[:, :, 2]) ./ max.(1.0, abs.(ref_open[:, :, 2]))
    @test maximum(s_err) < held_out
    phase = atan.(transpose(sphi), transpose(cphi))
    phase_err = abs.(angle.(cis.(phase .- ref_open[:, :, 3])))
    @test maximum(phase_err) < held_out

    # Neutral s-wave exact forms across threshold
    mass_n = 900.0
    exp_n = build_coulomb_expansion(0, mass_n, radius, (-2.0, 5.0), 1)
    @test length(exp_n.lower) > 2
    @test Set(exp_n.is_open) == Set([0.0, 1.0])
    e_neg = [-2.0, -0.5, -0.05, -0.002]
    e_pos = [0.002, 0.05, 0.5, 5.0]
    pn, sn, cn, spn = evaluate_coulomb_expansion(exp_n, vcat(e_neg, e_pos))
    k_vec = sqrt.(2.0 * mass_n .* abs.(vcat(e_neg, e_pos))) ./ HBAR_C_MEV_FM
    rho_vec = k_vec .* radius
    @test pn[1, 1:4] == zeros(4)
    @test isapprox(sn[1, 1:4], -rho_vec[1:4]; rtol = held_out, atol = held_out)
    @test isapprox(pn[1, 5:8], rho_vec[5:8]; rtol = held_out)
    @test isapprox(sn[1, 5:8], zeros(4); atol = held_out)

    # Charged threshold bridge (16O+d0 and 17O+p1)
    for (zp, m_p, r_p) in ((8, 1666.301, 5.1027), (8, 886.322, 4.8212))
        exp_b = build_coulomb_expansion(zp, m_p, r_p, (-1.5, 1.6), n_ell)
        eta_max = MAX_COULOMB_EXPONENT / (2.0 * pi)
        open_start = max(
            DEFAULT_THRESHOLD_GAP_MEV,
            m_p * (FINE_STRUCTURE_CONSTANT * zp / eta_max)^2 / 2.0,
        )
        eps = 1.0e-14
        _, s_left, _, _ = evaluate_coulomb_expansion(
            exp_b, [-DEFAULT_THRESHOLD_GAP_MEV - eps, -DEFAULT_THRESHOLD_GAP_MEV + eps]
        )
        @test maximum(abs.(s_left[:, 2] .- s_left[:, 1])) < 1.0e-10
        _, s_right, _, _ = evaluate_coulomb_expansion(
            exp_b, [open_start - eps, open_start + eps]
        )
        @test maximum(abs.(s_right[:, 2] .- s_right[:, 1])) < 1.0e-10

        p_br, _, _, _ = evaluate_coulomb_expansion(
            exp_b, collect(range(-DEFAULT_THRESHOLD_GAP_MEV, open_start - 1.0e-7; length = 5))
        )
        @test all(==(0.0), p_br)
    end

    # Clipping and validation
    p_edge, s_edge, _, _ = evaluate_coulomb_expansion(exp_open, [0.05, 5.0])
    p_out, s_out, _, _ = evaluate_coulomb_expansion(exp_open, [0.01, 9.0])
    @test p_out == p_edge
    @test s_out == s_edge
    @test_throws ArgumentError build_coulomb_expansion(-1, mass, radius, (0.5, 1.0), 1)
    @test_throws ArgumentError coulomb_values(charge, mass, radius, [-0.1, 0.1], 1)

    @test coulomb_relative_phase(2.5, 0) == 0.0
    @test coulomb_relative_phase(2.5, 2) ≈ atan(2.5) + atan(1.25)
end
