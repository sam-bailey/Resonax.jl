using ForwardDiff
using LinearAlgebra
using Resonax
using Test

function _rmatrix_regular_case()
    energies = [-0.5, 0.7, 1.8]
    widths = [0.12 -0.04 0.09; 0.03 0.11 -0.08]
    l_minus_b = [0.25 + 0.6im, -0.15 + 0.35im]
    return energies, widths, l_minus_b, 0.2
end

@testset "R-matrix routes, slopes, and Daleckii-Krein smoothness" begin
    @testset "Route selector chooses smaller dimension and level on ties" begin
        @test select_rmatrix_route(4, 2) === :level
        @test select_rmatrix_route(3, 3) === :level
        @test select_rmatrix_route(2, 5) === :channel
        @test select_rmatrix_route(2, 0) === :level
        @test_throws TypeError select_rmatrix_route(true, 1)
        @test_throws ArgumentError select_rmatrix_route(0, 1)
        @test_throws ArgumentError select_rmatrix_route(1, -1)
    end

    @testset "Level and channel routes match with smooth background" begin
        energies, widths, boundary, energy = _rmatrix_regular_case()
        l_slope = [0.4 + 0.15im, 0.25 + 0.1im]
        r0_triu = [0.12, -0.05, 0.08]
        r_bg = unpack_r0(r0_triu, 2)
        r_bg_slope = [0.04 0.0; 0.0 0.03]

        lvl_x = level_matrix_route(energies, widths, boundary, energy; r_bg = r_bg)
        ch_x = channel_matrix_route(energies, widths, boundary, energy; r_bg = r_bg)
        @test isapprox(lvl_x, ch_x; rtol = 1.0e-13, atol = 1.0e-14)
        @test isapprox(lvl_x, transpose(lvl_x); rtol = 1.0e-13, atol = 1.0e-14)
        @test isapprox(reduced_rmatrix_response(energies, widths, boundary, energy; r_bg = r_bg), ch_x; rtol = 1.0e-14, atol = 1.0e-15)

        empty_e = Float64[]
        empty_g = zeros(Float64, 2, 0)
        el = level_matrix_route(empty_e, empty_g, boundary, energy; r_bg = r_bg)
        ec = channel_matrix_route(empty_e, empty_g, boundary, energy; r_bg = r_bg)
        expected_empty = (Matrix{ComplexF64}(I, 2, 2) .- ComplexF64.(r_bg) .* transpose(boundary)) \ ComplexF64.(r_bg)
        @test isapprox(el, expected_empty; rtol = 1.0e-13, atol = 1.0e-14)
        @test isapprox(ec, expected_empty; rtol = 1.0e-13, atol = 1.0e-14)
        @test level_matrix_route(empty_e, empty_g, boundary, energy) == zeros(ComplexF64, 2, 2)

        lvl_ds = level_determinant_slope(energies, widths, boundary, l_slope, energy; r_bg = r_bg, r_bg_slope = r_bg_slope)
        ch_ds = channel_determinant_slope(energies, widths, boundary, l_slope, energy; r_bg = r_bg, r_bg_slope = r_bg_slope)
        @test isapprox(lvl_ds, ch_ds; rtol = 1.0e-13, atol = 1.0e-14)

        function full_det(de::Float64)
            e_at = energy + de
            l_at = boundary .+ de .* l_slope
            bg_at = ComplexF64.(r_bg .+ de .* r_bg_slope)
            r_at = bg_at .+ (widths ./ transpose(energies .- e_at)) * transpose(widths)
            return prod(energies .- e_at) * det(Matrix{ComplexF64}(I, 2, 2) .- r_at .* transpose(l_at))
        end
        h = 1.0e-7
        fd = (log(full_det(h)) - log(full_det(-h))) / (2.0 * h)
        @test isapprox(lvl_ds, fd; rtol = 1.0e-7)

        @test isapprox(
            level_determinant_slope(empty_e, empty_g, boundary, l_slope, energy; r_bg = r_bg, r_bg_slope = r_bg_slope),
            channel_determinant_slope(empty_e, empty_g, boundary, l_slope, energy; r_bg = r_bg, r_bg_slope = r_bg_slope);
            rtol = 1.0e-13,
            atol = 1.0e-14,
        )

        # Bare pole evaluation and decoupled zero-width level stay finite and agree.
        @test isapprox(
            level_matrix_route(energies, widths, boundary, energies[2]),
            channel_matrix_route(energies, widths, boundary, energies[2]);
            rtol = 1.0e-6,
            atol = 1.0e-7,
        )
        g_dec = [0.12 0.0 0.09; 0.03 0.0 -0.08]
        @test isapprox(
            level_matrix_route(energies, g_dec, boundary, energy; r_bg = r_bg),
            channel_matrix_route(energies, g_dec, boundary, energy; r_bg = r_bg);
            rtol = 1.0e-13,
            atol = 1.0e-14,
        )

        grad_u = ForwardDiff.gradient(
            v -> real(sum(unpack_r0(v, 2) .* [2.0 3.0; 5.0 7.0])),
            r0_triu,
        )
        @test isapprox(grad_u, [2.0, 8.0, 7.0]; rtol = 1.0e-14)
    end

    @testset "Determinant slopes match finite differences across dimensions" begin
        for (nc, nl) in ((1, 1), (1, 12), (3, 2), (3, 3), (3, 25), (6, 25))
            energies = nl == 1 ? [1.65] : collect(range(0.9, 2.4; length = nl))
            widths = [0.05 * sin(0.7 * i + 1.3 * j) for i in 1:nc, j in 1:nl]
            boundary = [0.2 * cos(i) + im * (0.2 + 0.1 * i) for i in 1:nc]
            l_slope = [0.3 * sin(i) + im * 0.15 * cos(i) for i in 1:nc]
            at = 1.5 - 0.01im
            @test isapprox(
                level_determinant_slope(energies, widths, boundary, l_slope, at),
                channel_determinant_slope(energies, widths, boundary, l_slope, at);
                rtol = 1.0e-12,
            )
            @test isapprox(
                log_determinant_slope(energies, widths, boundary, l_slope, at),
                level_determinant_slope(energies, widths, boundary, l_slope, at);
                rtol = 1.0e-12,
            )
        end
    end

    @testset "Daleckii-Krein second-order AD and C2 continuity" begin
        proton = Particle("p", 1, 938.272, "1/2+")
        c12 = Particle("12C", 6, 11177.9, "0+")
        c12_2 = Particle("12C(2+)", 6, 11177.9, "2+")
        sep = 1.94351
        el = ChannelPair(proton, c12)
        inel = ChannelPair(proton, c12_2; separation_energy_mev = sep + 4.43982)
        weight = 100.0

        dup_channels = [
            ReactionChannel("p1", el, 1, "1/2"),
            ReactionChannel("p2", el, 1, "1/2"),
        ]
        dup_bg = zero_background("3/2-", ["p1", "p2"]; order = :linear, reference_energy_mev = sep + 5.5, min_width_mev = 2.5)
        dup_rx = Reaction(3.6, sep; channels = dup_channels, levels = Level[], backgrounds = [dup_bg])
        dup_spec, dup_p0 = compile_reaction(dup_rx; energy_range_mev = (4.8, 6.2))
        dup_sms, dup_sma = build_background_smoothness(dup_rx, dup_spec, (4.8, 6.2))

        function eval_dup(θ)
            s0 = SectorParams(dup_p0.sectors[1].energies_mev, dup_p0.sectors[1].gammas, θ[1:3], θ[4:5], false)
            p = Params([s0])
            return background_smoothness_penalty(dup_spec, p, dup_sms, dup_sma, weight)[1]
        end

        v_dir = [0.4, -0.3, 0.5, 0.2, -0.6]
        eps_fd = 1.0e-6
        grad_dup(x) = ForwardDiff.gradient(eval_dup, x)
        function hvp_dup(x, v)
            t = ForwardDiff.Dual{Nothing}(0.0, 1.0)
            g = ForwardDiff.gradient(θ -> eval_dup(θ), x .+ t .* v)
            return [ForwardDiff.partials(gi, 1) for gi in g]
        end

        for (label, x) in (
                ("r0_zero", zeros(5)),
                ("equal_cubic", [1.2, 0.0, 1.2, 0.0, 0.0]),
                ("equal_wall", [1.75, 0.0, 1.75, 0.25, 0.25]),
                ("distinct_complex", [1.15, 0.25, 0.95, 0.35, 0.15]),
            )
            hv = hvp_dup(x, v_dir)
            @test all(isfinite, hv)
            fd = (grad_dup(x .+ eps_fd .* v_dir) .- grad_dup(x .- eps_fd .* v_dir)) ./ (2.0 * eps_fd)
            @test isapprox(hv, fd; rtol = 1.0e-5, atol = 1.0e-6)
        end

        # C2 continuity across s = r_hard for the wall spectral term.
        r_soft, r_hard, r_wall = 0.52, 0.8, 1.2
        wall_of_s(s) = Resonax._spectral_sum(fill(Complex(s * s, zero(s)), 1, 1), r_soft, r_hard, r_wall, :wall)
        g_wall(s) = ForwardDiff.derivative(wall_of_s, s)
        h_wall(s) = ForwardDiff.derivative(g_wall, s)
        s_left = r_hard - 1.0e-5
        s_right = r_hard + 1.0e-5
        @test g_wall(s_left) == 0.0
        @test h_wall(s_left) == 0.0
        @test abs(g_wall(s_right)) < 1.0e-8
        @test abs(h_wall(s_right)) < 5.0e-4

        # Subset bg.channels matches full 3-channel padded R0 up to 2nd derivative.
        ch3 = [
            ReactionChannel("p", el, 1, "1/2"),
            ReactionChannel("p'", inel, 1, "3/2"),
            ReactionChannel("p''", inel, 1, "5/2"),
        ]
        bg_sub = zero_background("3/2-", ["p"]; order = :constant, reference_energy_mev = sep + 5.5, min_width_mev = 10.0)
        bg_full = zero_background("3/2-", ["p", "p'", "p''"]; order = :constant, reference_energy_mev = sep + 5.5, min_width_mev = 10.0)
        lvl3 = Level("3/2-", sep + 5.5, Dict("p" => Amplitude(0.1), "p'" => Amplitude(0.1), "p''" => Amplitude(0.1)))
        rx_sub = Reaction(3.6, sep; channels = ch3, levels = [lvl3], backgrounds = [bg_sub])
        rx_full = Reaction(3.6, sep; channels = ch3, levels = [lvl3], backgrounds = [bg_full])
        spec_sub, p_sub0 = compile_reaction(rx_sub; energy_range_mev = (4.8, 6.2))
        spec_full, p_full0 = compile_reaction(rx_full; energy_range_mev = (4.8, 6.2))
        sms_sub, sma_sub = build_background_smoothness(rx_sub, spec_sub, (4.8, 6.2))
        sms_full, sma_full = build_background_smoothness(rx_full, spec_full, (4.8, 6.2))
        @test sms_sub[1].channel_indices == [1]

        function eval_sub(r0_val)
            T = typeof(r0_val)
            r0 = T[r0_val, zero(T), zero(T), zero(T), zero(T), zero(T)]
            s0 = SectorParams(p_sub0.sectors[1].energies_mev, p_sub0.sectors[1].gammas, r0, p_sub0.sectors[1].r1_diag, false)
            return background_smoothness_penalty(spec_sub, Params([s0]), sms_sub, sma_sub, weight)[1]
        end
        function eval_full(r0_val)
            T = typeof(r0_val)
            r0 = T[r0_val, zero(T), zero(T), zero(T), zero(T), zero(T)]
            s0 = SectorParams(p_full0.sectors[1].energies_mev, p_full0.sectors[1].gammas, r0, p_full0.sectors[1].r1_diag, false)
            return background_smoothness_penalty(spec_full, Params([s0]), sms_full, sma_full, weight)[1]
        end

        r_val = 1.4
        @test eval_sub(r_val) > 0.0
        @test isapprox(eval_sub(r_val), eval_full(r_val); rtol = 1.0e-12)
        @test isapprox(ForwardDiff.derivative(eval_sub, r_val), ForwardDiff.derivative(eval_full, r_val); rtol = 1.0e-12)
        h_sub = ForwardDiff.derivative(x -> ForwardDiff.derivative(eval_sub, x), r_val)
        h_full = ForwardDiff.derivative(x -> ForwardDiff.derivative(eval_full, x), r_val)
        @test isfinite(h_sub) && isfinite(h_full)
        @test isapprox(h_sub, h_full; rtol = 1.0e-10)
    end

    @testset "A non-finite background matrix marks the point invalid" begin
        # Regression: a fit trial point gave a non-finite M_bg^-1 dM_bg/dE, and the
        # spectral sum threw in `eigvals`. The penalty must report `valid = false`.
        proton = Particle("p", 1, 938.272, "1/2+")
        c12 = Particle("12C", 6, 11177.9, "0+")
        sep = 1.94351
        el = ChannelPair(proton, c12)
        channels = [ReactionChannel("p", el, 1, "1/2")]
        bg = zero_background("1/2-", ["p"]; order = :constant, reference_energy_mev = sep + 5.5, min_width_mev = 10.0)
        rx = Reaction(3.6, sep; channels = channels, levels = Level[], backgrounds = [bg])
        spec, p0 = compile_reaction(rx; energy_range_mev = (4.8, 6.2))
        sms, sma = build_background_smoothness(rx, spec, (4.8, 6.2))
        with_r0(r0) = Params([SectorParams(p0.sectors[1].energies_mev, p0.sectors[1].gammas, [r0], p0.sectors[1].r1_diag, false)])

        pen, ok = background_smoothness_penalty(spec, with_r0(0.1), sms, sma, 100.0)
        @test ok && isfinite(pen)
        # R0 * (L - B) overflows, so M_bg and dM_bg/dE are infinite and their ratio is NaN.
        pen, ok = background_smoothness_penalty(spec, with_r0(floatmax(Float64)), sms, sma, 100.0)
        @test !ok
        pen, ok = background_smoothness_penalty(spec, with_r0(NaN), sms, sma, 100.0)
        @test !ok
    end
end
