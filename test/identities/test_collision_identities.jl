using ForwardDiff
using LinearAlgebra
using Resonax
using Test

@testset "Collision matrix identities and rational Brune equivalence" begin
    @testset "Unitarity, complex symmetry, and closed-channel AD safety" begin
        energies = [-0.4, 0.9, 2.3]
        widths = [0.22 -0.08 0.14; 0.05 0.19 -0.11; -0.06 0.07 0.25]
        p_all = [0.42, 0.31, 0.18]
        s_all = [0.12, -0.25, 0.08]
        b_all = [0.05, -0.1, 0.02]
        phi = [0.35, -0.22, 0.48]
        cphi = cos.(phi)
        sphi = sin.(phi)

        u = collision_matrix(energies, widths, p_all, s_all, b_all, 1.1; cos_phi = cphi, sin_phi = sphi)
        @test size(u) == (3, 3)
        @test isapprox(u' * u, Matrix{ComplexF64}(I, 3, 3); rtol = 1.0e-13, atol = 1.0e-14)
        @test isapprox(transpose(u), u; rtol = 1.0e-13, atol = 1.0e-14)

        # Open-subspace unitarity when channels 2 and 3 are closed (P = 0) and zero NaNs under AD.
        p_mix = [0.42, 0.0, 0.0]
        u_mix = collision_matrix(energies, widths, p_mix, s_all, b_all, 1.1; cos_phi = cphi, sin_phi = sphi)
        @test isapprox(abs2(u_mix[1, 1]), 1.0; rtol = 1.0e-13)
        @test isapprox(transpose(u_mix), u_mix; rtol = 1.0e-13, atol = 1.0e-14)

        grad_e = ForwardDiff.gradient(
            ev -> real(abs2(collision_matrix(ev, widths, p_mix, s_all, b_all, 1.1; cos_phi = cphi, sin_phi = sphi)[1, 1])),
            energies,
        )
        @test all(isfinite, grad_e)
        @test !any(isnan, grad_e)
    end

    @testset "Single-level Breit-Wigner limit" begin
        e0 = 1.25
        gamma = [0.18, -0.11]
        p = [0.35, 0.22]
        b = [0.0, 0.0]
        s = [0.0, 0.0]
        E = 1.31
        u = collision_matrix([e0], reshape(gamma, 2, 1), p, s, b, E)
        gamma_c = 2.0 .* p .* (gamma .^ 2)
        gamma_tot = sum(gamma_c)
        denom = (e0 - E) - 0.5im * gamma_tot
        @test isapprox(abs2(u[1, 2]), (gamma_c[1] * gamma_c[2]) / abs2(denom); rtol = 1.0e-14)
    end

    @testset "Rational Brune vs brune_to_formal parity under nested ForwardDiff" begin
        p = Particle("p", 1, 938.272, "1/2+")
        c12 = Particle("12C", 6, 11177.9, "0+")
        c12_2 = Particle("12C(2+)", 6, 11177.9, "2+")
        sep = 1.94351
        el = ChannelPair(p, c12)
        inel = ChannelPair(p, c12_2; separation_energy_mev = sep + 4.43982)
        ch1 = ReactionChannel("p0", el, 1, "1/2")
        ch2 = ReactionChannel("p1", inel, 1, "3/2")
        bg = Background("3/2-", ["p0", "p1"], [0.08 -0.02; -0.02 0.05]; r1 = [0.015, 0.01], reference_energy_mev = sep + 5.0)
        lvls = [
            Level("3/2-", sep + 4.8, Dict("p0" => Amplitude(0.32), "p1" => Amplitude(-0.18))),
            Level("3/2-", sep + 5.6, Dict("p0" => Amplitude(0.21), "p1" => Amplitude(0.29))),
        ]
        rxn = Reaction(3.6, sep; channels = [ch1, ch2], levels = lvls, parameters = :observed, backgrounds = [bg])
        spec, params0 = compile_reaction(rxn; energy_range_mev = (4.6, 6.0))
        sec_spec = spec.sectors[1]

        e_ex = 5.15 + sep
        shifts_at, _ = Resonax.evaluate_coulomb_shift_and_slope(spec.coulomb_expansions[1], 5.15, 1), nothing
        sh1, _ = Resonax.evaluate_coulomb_shift_and_slope(spec.coulomb_expansions[1], 5.15, 1)
        sh2, _ = Resonax.evaluate_coulomb_shift_and_slope(spec.coulomb_expansions[2], 5.15 + sep - inel.separation_energy_mev, 1)
        pv1, _, _, _ = evaluate_coulomb_expansion(spec.coulomb_expansions[1], 5.15)
        pv2, _, _, _ = evaluate_coulomb_expansion(spec.coulomb_expansions[2], 5.15 + sep - inel.separation_energy_mev)
        l_minus_b = [
            ComplexF64(sh1 - sec_spec.boundary_conditions[1], pv1[2]),
            ComplexF64(sh2 - sec_spec.boundary_conditions[2], pv2[2]),
        ]

        # Primal parity between rational Brune and generalized eigensolve to < 1e-13.
        st = brune_sector_state(spec, sec_spec, params0.sectors[1])
        r_bg, _ = sector_background(sec_spec, params0.sectors[1], e_ex)
        resp_rational = brune_rmatrix_response(st.m_mat, st.n_mat, st.g_eff, l_minus_b, e_ex; r_bg = r_bg, decoupled = st.decoupled)
        fp = formal_params(spec, params0)
        resp_formal = reduced_rmatrix_response(fp.sectors[1].energies_mev, fp.sectors[1].gammas, l_minus_b, e_ex; r_bg = r_bg)
        @test isapprox(resp_rational, resp_formal; rtol = 1.0e-13, atol = 1.0e-14)

        # Nested ForwardDiff.Dual{Dual{Float64}} HVP vs central finite difference.
        function scalar_obs(theta)
            T = eltype(theta)
            sec_p = SectorParams{T}(theta[1:2], reshape(theta[3:6], 2, 2), T.(theta[7:9]), T.(theta[10:11]), true)
            st_d = brune_sector_state(spec, sec_spec, sec_p)
            r_bg_d, _ = sector_background(sec_spec, sec_p, e_ex)
            res = brune_rmatrix_response(st_d.m_mat, st_d.n_mat, st_d.g_eff, l_minus_b, e_ex; r_bg = r_bg_d, decoupled = st_d.decoupled)
            return real(res[1, 1]) + imag(res[2, 1])
        end

        x0 = vcat(
            params0.sectors[1].energies_mev,
            vec(params0.sectors[1].gammas),
            params0.sectors[1].r0_triu,
            params0.sectors[1].r1_diag,
        )
        v0 = [0.2, -0.15, 0.3, -0.1, 0.25, 0.15, 0.05, -0.02, 0.04, 0.03, -0.02]
        grad_x0 = ForwardDiff.gradient(scalar_obs, x0)
        t_dual = ForwardDiff.Dual{Nothing}(0.0, 1.0)
        g_dual = ForwardDiff.gradient(scalar_obs, x0 .+ t_dual .* v0)
        hvp_ad = [ForwardDiff.partials(gi, 1) for gi in g_dual]
        eps_fd = 1.0e-6
        hvp_fd = (ForwardDiff.gradient(scalar_obs, x0 .+ eps_fd .* v0) .- ForwardDiff.gradient(scalar_obs, x0 .- eps_fd .* v0)) ./ (2.0 * eps_fd)
        @test all(isfinite, grad_x0)
        @test all(isfinite, hvp_ad)
        @test isapprox(hvp_ad, hvp_fd; rtol = 1.0e-6, atol = 1.0e-8)
    end
end
