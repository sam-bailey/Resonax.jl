using ForwardDiff
using Resonax
using Test

include(joinpath(@__DIR__, "azure2_fixtures.jl"))

const _AZR_ROOT = joinpath(@__DIR__, "..", "fixtures", "azure2")

@testset "AZURE2 and 18F forward gates" begin
    # The forward gates compare with full-precision AZURE2 output (15 digits). Each row
    # must agree to max(AZURE2_EXACT_RTOL, GSL Coulomb error of the row); see
    # azure2_row_tolerances and tools/azure2/gsl/gsl_coulomb_check.jl.
    u = AZURE2_AMU_MEV

    @testset "12c_pg elastic forward gate" begin
        fix_dir = joinpath(_AZR_ROOT, "12c_pg")
        rxn = load_12c_pg_reaction()
        file = "AZUREOut_aa=1_R=1.out"
        secs = _split_blank_sections(read(joinpath(fix_dir, "output", file), String))
        mats = [_read_azr_matrix(s) for s in secs]
        tols = azure2_row_tolerances(fix_dir, file)
        all_e = reduce(vcat, [m[:, 1] for m in mats])
        spec, params = compile_reaction(rxn; energy_range_mev = extrema(all_e))

        @test length(mats) == 3
        chi2_tot_jl = 0.0
        chi2_tot_az = 0.0
        # Lab angles of the three elastic segments in 12c_pg.azr.
        for (mat, tol, theta_lab) in zip(mats, tols, (84.3, 114.5, 144.1))
            e_cm, thetas, xs_az, data, err = mat[:, 1], mat[:, 3], mat[:, 4], mat[:, 6], mat[:, 7]
            @test all(isapprox.(thetas, lab_to_cm_deg(theta_lab, 1.00728u, 12u, 1.00728u, 12u, 1.0, 1.0); atol = 1.0e-6))
            xs_jl = forward(spec, params, e_cm, thetas; unit = :barn)
            @test all(abs.(xs_jl ./ xs_az .- 1.0) .<= tol)
            chi2_jl = sum(((xs_jl .- data) ./ err) .^ 2)
            chi2_az = sum(((xs_az .- data) ./ err) .^ 2)
            @test isapprox(chi2_jl, chi2_az; rtol = 1.0e-4)
            chi2_tot_jl += chi2_jl
            chi2_tot_az += chi2_az
        end
        @test isapprox(chi2_tot_jl, chi2_tot_az; rtol = 1.0e-4)
    end

    @testset "14n_p spin-1 target forward gate" begin
        fix_dir = joinpath(_AZR_ROOT, "14n_p")
        rxn = load_14n_p_reaction()
        file = "AZUREOut_aa=1_R=1.extrap"
        secs = _split_blank_sections(read(joinpath(fix_dir, "output", file), String))
        mats = [_read_azr_matrix(s) for s in secs]
        tols = azure2_row_tolerances(fix_dir, file)
        all_e = reduce(vcat, [m[:, 1] for m in mats])
        spec, params = compile_reaction(rxn; energy_range_mev = extrema(all_e))

        @test length(mats) == 3
        for (mat, tol, theta_lab) in zip(mats, tols, (45.0, 90.0, 135.0))
            e_cm, thetas, xs_az = mat[:, 1], mat[:, 3], mat[:, 4]
            @test all(isapprox.(thetas, lab_to_cm_deg(theta_lab, 1.00728u, 14.00307u, 1.00728u, 14.00307u, 1.0, 1.0); atol = 1.0e-6))
            xs_jl = forward(spec, params, e_cm, thetas; unit = :barn)
            @test all(abs.(xs_jl ./ xs_az .- 1.0) .<= tol)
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
        files = ["AZUREOut_aa=1_R=$(r).extrap" for r in (1, 2)]
        mats_by_ep = [[_read_azr_matrix(s) for s in _split_blank_sections(read(joinpath(fix_dir, "output", f), String))] for f in files]
        tols_by_ep = [azure2_row_tolerances(fix_dir, f) for f in files]
        all_e = reduce(vcat, [m[:, 1] for mats in mats_by_ep for m in mats])
        spec, params = compile_reaction(rxn; energy_range_mev = extrema(all_e))

        @test length(spec.pairs) == 2
        @test length(spec.coulomb_expansions) == 2
        @test spec.sectors[1].pair_indices == [1, 2]

        # Exit pair 2 (p + 16O) opens 4.0 - 1.94351 MeV above the entrance threshold.
        q_gap = 4.0 - 1.94351
        exit_masses = ((1.00728u, 12u), (1.00728u, 15.9949u))
        for ep in (1, 2)
            @test length(mats_by_ep[ep]) == 3
            for (mat, tol, theta_lab) in zip(mats_by_ep[ep], tols_by_ep[ep], (45.0, 90.0, 135.0))
                e_cm, th_az, xs_az = mat[:, 1], mat[:, 3], mat[:, 4]
                open_rows = isfinite.(th_az)
                e_out = ep == 1 ? e_cm : e_cm .- q_gap
                @test open_rows == (e_out .> 0.0)
                th_kin = [
                    open_rows[i] ? lab_to_cm_deg(theta_lab, 1.00728u, 12u, exit_masses[ep]..., e_cm[i], e_out[i]) : theta_lab
                        for i in eachindex(e_cm)
                ]
                @test all(isapprox.(th_az[open_rows], th_kin[open_rows]; atol = 1.0e-6))

                xs_jl = forward(spec, params, e_cm, th_kin; exit_pair_index = ep, unit = :barn)
                @test all(abs.(xs_jl[open_rows] ./ xs_az[open_rows] .- 1.0) .<= tol[open_rows])
                # Below the exit threshold, both codes give zero.
                @test all(xs_az[.!open_rows] .== 0.0)
                @test all(abs.(xs_jl[.!open_rows]) .< 1.0e-12)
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

        # Exact HVP: forward-over-forward, with ForwardDiff tags on both levels.
        hvp_ad = ForwardDiff.derivative(t -> ForwardDiff.gradient(f18_chi2_on_3m, x_3m .+ t .* v_3m), 0.0)

        # Reference: Richardson-extrapolated central difference of the exact gradient.
        # The truncation error of one central difference is O(h^2): 6e-6 at h = 1e-5.
        # The fold noise (about 1e-11 relative) gives 3e-5 at h = 1e-7. With h = 1e-5,
        # Richardson removes the h^2 term and the result agrees to about 1e-7.
        central(h) = (
            ForwardDiff.gradient(f18_chi2_on_3m, x_3m .+ h .* v_3m) .-
                ForwardDiff.gradient(f18_chi2_on_3m, x_3m .- h .* v_3m)
        ) ./ (2.0 * h)
        h_fd = 1.0e-5
        hvp_fd = (4.0 .* central(h_fd / 2) .- central(h_fd)) ./ 3.0
        @test all(isfinite, hvp_ad)
        @test isapprox(hvp_ad, hvp_fd; rtol = 1.0e-6, atol = 1.0e-6)
    end
end
