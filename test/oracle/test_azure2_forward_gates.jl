using ForwardDiff
using Resonax
using Test

include(joinpath(@__DIR__, "azure2_fixtures.jl"))

const _AZR_ROOT = joinpath(@__DIR__, "..", "fixtures", "azure2")

@testset "AZURE2 and 18F forward gates" begin
    @testset "12c_pg elastic forward gate" begin
        fix_dir = joinpath(_AZR_ROOT, "12c_pg")
        rxn = load_12c_pg_reaction()
        out_path = joinpath(fix_dir, "output", "AZUREOut_aa=1_R=1.out")
        secs = _split_blank_sections(read(out_path, String))
        mats = [_read_azr_matrix(s) for s in secs]
        all_e = reduce(vcat, [m[:, 1] for m in mats])
        spec, params = compile_reaction(rxn; energy_range_mev = extrema(all_e))

        @test length(mats) == 3
        chi2_tot_jl = 0.0
        chi2_tot_az = 0.0
        for (idx, (mat, exp_theta)) in enumerate(zip(mats, (89.1, 146.9, 166.9)))
            e_cm = mat[:, 1]
            thetas = mat[:, 3]
            xs_az = mat[:, 4]
            data = mat[:, 6]
            err = mat[:, 7]
            xs_jl = forward(spec, params, e_cm, thetas; unit = :barn)
            rel = abs.(xs_jl .- xs_az) ./ xs_az
            @test isapprox(thetas[1], exp_theta; atol = 0.1)
            @test sum(rel) / length(rel) < 1.5e-3
            @test maximum(rel) < 1.0e-2
            chi2_jl = sum(((xs_jl .- data) ./ err) .^ 2)
            chi2_az = sum(((xs_az .- data) ./ err) .^ 2)
            @test abs(chi2_jl - chi2_az) / chi2_az < 1.0e-2
            chi2_tot_jl += chi2_jl
            chi2_tot_az += chi2_az
        end
        @test abs(chi2_tot_jl - chi2_tot_az) / chi2_tot_az < 1.0e-2
    end

    @testset "14n_p spin-1 target forward gate" begin
        fix_dir = joinpath(_AZR_ROOT, "14n_p")
        rxn = load_14n_p_reaction()
        out_path = joinpath(fix_dir, "output", "AZUREOut_aa=1_R=1.extrap")
        secs = _split_blank_sections(read(out_path, String))
        mats = [_read_azr_matrix(s) for s in secs]
        all_e = reduce(vcat, [m[:, 1] for m in mats])
        spec, params = compile_reaction(rxn; energy_range_mev = extrema(all_e))

        @test length(mats) == 3
        for (mat, exp_theta) in zip(mats, (60.0, 120.0, 165.0))
            e_cm = mat[:, 1]
            thetas = mat[:, 3]
            xs_az = mat[:, 4]
            xs_jl = forward(spec, params, e_cm, thetas; unit = :barn)
            rel = abs.(xs_jl .- xs_az) ./ xs_az
            @test isapprox(thetas[1], exp_theta; atol = 0.1)
            @test sum(rel) / length(rel) < 2.0e-3
            @test maximum(rel) < 1.0e-2
        end
    end

    @testset "inelastic_fit at AZURE2 best fit forward gate" begin
        fix_dir = joinpath(_AZR_ROOT, "inelastic_fit")
        start = Resonax.reaction_from_file(joinpath(fix_dir, "start.json"); zero_based = true)
        best = load_azr_best_fit(fix_dir, start)
        segs = load_azr_fit_segments(fix_dir)
        @test [ds.exit_pair for (ds, _) in segs] == [1, 1, 2, 2]

        all_e = reduce(vcat, [ds.energies_mev for (ds, _) in segs])
        spec, params = compile_reaction(best; energy_range_mev = extrema(all_e))
        exp_chi2_seg = (74.855, 88.6061, 67.2292, 73.1059)
        chi2_tot = 0.0
        for ((ds, az_fit), exp_c) in zip(segs, exp_chi2_seg)
            pred = forward(spec, params, ds.energies_mev, ds.theta_deg; exit_pair_index = ds.exit_pair, unit = :barn)
            rel = abs.(pred ./ az_fit .- 1.0)
            @test sum(rel) / length(rel) < 1.0e-3
            @test maximum(rel) < 3.0e-3
            c2 = sum(((pred .- ds.values) ./ ds.sigma) .^ 2)
            @test isapprox(c2, exp_c; rtol = 0.01)
            chi2_tot += c2
        end
        @test isapprox(chi2_tot, 303.796; rtol = 0.01)
    end

    @testset "multi_pair_synthetic forward gate" begin
        fix_dir = joinpath(_AZR_ROOT, "multi_pair_synthetic")
        rxn = load_multi_pair_synthetic_reaction()
        files = [joinpath(fix_dir, "output", "AZUREOut_aa=1_R=$(r).extrap") for r in (1, 2)]
        mats_by_ep = [[_read_azr_matrix(s) for s in _split_blank_sections(read(f, String))] for f in files]
        all_e = reduce(vcat, [m[:, 1] for mats in mats_by_ep for m in mats])
        spec, params = compile_reaction(rxn; energy_range_mev = extrema(all_e))

        @test length(spec.pairs) == 2
        @test length(spec.coulomb_expansions) == 2
        @test spec.sectors[1].pair_indices == [1, 2]

        for (ep, expected_thetas, mean_tol) in (
                (1, (48.403, 94.815, 138.4), 2.0e-3),
                (2, (51.266, 98.879, 141.265), 5.0e-3),
            )
            mats = mats_by_ep[ep]
            @test length(mats) == 3
            for (mat, exp_theta) in zip(mats, expected_thetas)
                e_cm = mat[:, 1]
                th_rep = mat[:, 3]
                xs_az = mat[:, 4]
                finite_th = filter(isfinite, th_rep)
                sort!(finite_th)
                th_nom = finite_th[cld(length(finite_th), 2)]
                thetas = [isfinite(t) ? t : th_nom for t in th_rep]
                @test isapprox(th_nom, exp_theta; atol = 0.01)

                xs_jl = forward(spec, params, e_cm, thetas; exit_pair_index = ep, unit = :barn)
                open_mask = xs_az .>= 1.0e-9
                rel = abs.(xs_jl[open_mask] .- xs_az[open_mask]) ./ xs_az[open_mask]
                @test sum(rel) / length(rel) < mean_tol
                @test maximum(rel) < 1.0e-2
                closed_mask = .!open_mask
                if any(closed_mask)
                    @test maximum(abs, xs_jl[closed_mask]) < 1.0e-8
                else
                    @test ep == 1
                end
            end
        end
    end

    @testset "AZURE2 analytic fold gates (fold_n12c, fold_p14n, fold_multi_pair)" begin
        for cname in ("fold_n12c", "fold_p14n", "fold_multi_pair")
            fc = load_fold_case(joinpath(_AZR_ROOT, cname))
            spec, params = compile_reaction(fc.reaction)
            fold = build_analytic_fold(spec, fc.energies_mev, fc.theta_deg, fc.sigma_mev)
            bstate = Resonax._build_broadened_state(spec, params, fold)
            bare_jl = real.(
                Resonax._cross_section_complex(
                    spec, params, bstate, fold, ComplexF64.(fc.bare_energies_mev), fc.bare_energies_mev, fc.exit_pair_index
                )
            )[:, 1] .* FM2_TO_BARN
            @test isapprox(bare_jl, fc.bare; rtol = 1.0e-5)

            folded_jl = forward_analytic_fold(spec, params, fold; exit_pair_index = fc.exit_pair_index, unit = :barn)
            brute_jl = gaussian_fold_of_grid(fc.bare_energies_mev, bare_jl, fc.energies_mev, fc.sigma_mev)
            @test isapprox(folded_jl, brute_jl; rtol = 1.0e-8)

            ref = gaussian_fold_of_grid(fc.bare_energies_mev, fc.bare, fc.energies_mev, fc.sigma_mev)
            @test isapprox(folded_jl, ref; rtol = 1.0e-5)

            diag = fold_diagnostics(spec, params, fold; exit_pair_index = fc.exit_pair_index)
            @test diag.ok

            emulated = azure2_convolution_of_grid(fc.bare_energies_mev, fc.bare, fc.energies_mev, fc.sigma_mev, fc.n_points)
            @test isapprox(emulated, fc.convolved; rtol = 1.0e-7)

            # Using unscaled lab width must miss the tolerance cleanly.
            fold_bad = build_analytic_fold(spec, fc.energies_mev, fc.theta_deg, fc.sigma_lab_mev)
            wrong = forward_analytic_fold(spec, params, fold_bad; exit_pair_index = fc.exit_pair_index, unit = :barn)
            @test maximum(abs.(wrong ./ ref .- 1.0)) > 10.0 * 1.0e-5
        end
    end

    @testset "18F thesis Table D.1 widths, 7-dataset fold diagnostics, and 0.6 keV 3- HVP" begin
        rxn = f18_thesis_reaction()
        rows = f18_read_table_d1()
        obs_lvls = observed_levels(rxn)
        @test length(obs_lvls) == 24
        found = Dict((o.jpi, round(o.energy_mev; digits = 6)) => o for o in obs_lvls)
        for r in rows
            o = found[(r.jpi, round(r.ex_mev; digits = 6))]
            w = o.widths_kev[r.channel_label]
            @test w !== nothing
            @test isapprox(w, r.gamma_kev; rtol = 1.0e-12, atol = 1.0e-12)
        end

        dss = f18_load_datasets(; in_fit = true)
        @test length(dss) == 7
        all_e = reduce(vcat, [d.energies_mev for d in dss])
        spec, params = compile_reaction(rxn; energy_range_mev = extrema(all_e))

        # Group datasets matching Problem's grouping: merge TTIK datasets if merge_energy_range holds, batch unfolded datasets.
        folded_ds = [d for d in dss if d.resolution !== nothing && any(>(0.0), per_point(d.resolution, n_points(d)).energy_sigma_mev)]
        unfolded_ds = [d for d in dss if d.resolution === nothing]
        @test length(folded_ds) == 2
        @test length(unfolded_ds) == 5
        d1, d2 = folded_ds[1], folded_ds[2]
        s1 = per_point(d1.resolution, n_points(d1)).energy_sigma_mev
        s2 = per_point(d2.resolution, n_points(d2)).energy_sigma_mev
        @test merge_energy_range(spec, (d1.energies_mev, s1), (d2.energies_mev, s2))

        merged_e = vcat(d1.energies_mev, d2.energies_mev)
        merged_th = vcat(d1.theta_deg, d2.theta_deg)
        merged_s = vcat(s1, s2)
        merged_ep = vcat(fill(d1.exit_pair, n_points(d1)), fill(d2.exit_pair, n_points(d2)))
        fold = build_analytic_fold(spec, merged_e, merged_th, merged_s; exit_pair_index = merged_ep)
        @test fold.exit_pairs == [1, 2]

        diag = fold_diagnostics(spec, params, fold)
        @test diag.ok
        @test diag.poles_found == diag.poles_expected == 24
        @test diag.poles_above_axis == 0
        @test diag.poles_dropped == 0
        @test diag.remainder_tail < 1.0e-11

        unf_e = reduce(vcat, [d.energies_mev for d in unfolded_ds])
        unf_th = reduce(vcat, [d.theta_deg for d in unfolded_ds])
        unf_ep = reduce(vcat, [fill(d.exit_pair, n_points(d)) for d in unfolded_ds])
        batch = UnfoldedBatch(unf_e, unf_ep)

        # Build scalar chi2 across all 7 datasets and verify exact ForwardDiff HVP on the 0.6 keV 3- resonance at 7.208 MeV.
        folded_vals = vcat(d1.values, d2.values)
        folded_sig = vcat(d1.sigma, d2.sigma)
        unf_vals = reduce(vcat, [d.values for d in unfolded_ds])
        unf_sig = reduce(vcat, [d.sigma for d in unfolded_ds])

        sec_3m = findfirst(s -> s.twice_j == 6 && s.parity == -1, spec.sectors)::Int
        idx_3m_lvl = findfirst(e -> isapprox(e, 7.208; atol = 1.0e-6), params.sectors[sec_3m].energies_mev)::Int

        function f18_chi2_on_3m(e_and_g::AbstractVector)
            T = eltype(e_and_g)
            secs = SectorParams{T}[
                if i == sec_3m
                    sp = params.sectors[i]
                    en = T.(sp.energies_mev)
                    gm = T.(sp.gammas)
                    en[idx_3m_lvl] = e_and_g[1]
                    ch_nz = findfirst(!=(0.0), sp.gammas[:, idx_3m_lvl])::Int
                    gm[ch_nz, idx_3m_lvl] = e_and_g[2]
                    SectorParams{T}(en, gm, T.(sp.r0_triu), T.(sp.r1_diag), sp.observed)
                else
                    sp = params.sectors[i]
                    SectorParams{T}(T.(sp.energies_mev), T.(sp.gammas), T.(sp.r0_triu), T.(sp.r1_diag), sp.observed)
                end
                    for i in eachindex(params.sectors)
            ]
            p_t = Params{T}(secs)
            pred_f = forward_analytic_fold(spec, p_t, fold; unit = :barn)
            pred_u = forward_unfolded_batch(spec, p_t, batch, unf_th; unit = :barn)
            return sum(((pred_f .- folded_vals) ./ folded_sig) .^ 2) +
                sum(((pred_u .- unf_vals) ./ unf_sig) .^ 2)
        end

        sp3 = params.sectors[sec_3m]
        ch3_nz = findfirst(!=(0.0), sp3.gammas[:, idx_3m_lvl])::Int
        x_3m = [sp3.energies_mev[idx_3m_lvl], sp3.gammas[ch3_nz, idx_3m_lvl]]
        v_3m = [1.0, 0.5]

        # Inner Tag on inner derivative, Outer Dual along v_3m.
        t_out = ForwardDiff.Dual{Nothing}(0.0, 1.0)
        g_dual = ForwardDiff.gradient(f18_chi2_on_3m, x_3m .+ t_out .* v_3m)
        hvp_ad = [ForwardDiff.partials(gi, 1) for gi in g_dual]

        eps_fd = 1.0e-7
        hvp_fd = (
            ForwardDiff.gradient(f18_chi2_on_3m, x_3m .+ eps_fd .* v_3m) .-
                ForwardDiff.gradient(f18_chi2_on_3m, x_3m .- eps_fd .* v_3m)
        ) ./ (2.0 * eps_fd)
        @test all(isfinite, hvp_ad)
        @test isapprox(hvp_ad, hvp_fd; rtol = 1.0e-6, atol = 1.0e-6)
    end
end
