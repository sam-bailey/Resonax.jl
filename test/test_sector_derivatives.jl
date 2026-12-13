using ForwardDiff
using JSON
using LinearAlgebra
using Random
using Resonax
using Test

isdefined(@__MODULE__, :load_azr_fit_segments) || include(joinpath(@__DIR__, "oracle", "azure2_fixtures.jl"))

function _optimizer_case(case::AbstractString)
    dir = joinpath(@__DIR__, "fixtures", "optimizer", case)
    info = JSON.parsefile(joinpath(dir, "problem.json"))
    rxn = Resonax.reaction_from_file(joinpath(dir, "start_reaction.json"); zero_based = true)
    files = sort(filter(f -> startswith(f, "dataset_"), readdir(dir)); by = f -> parse(Int, f[9:(end - 5)]))
    datasets = [Resonax.dataset_from_file(joinpath(dir, f); zero_based = true) for f in files]
    return rxn, datasets, info
end

# Compare the sector-factored value, gradient and Hessian with ForwardDiff on the
# whole objective. Both are exact derivatives of the same function, so they agree to
# rounding: measured <= 1.1e-12 (gradient) and <= 2.3e-13 (Hessian) in relative norm. The
# tolerances 1e-10 and 1e-9 leave room for cancellation in ill-conditioned entries.
function _check_against_forwarddiff(p::Problem, x::Vector{Float64}; brune_weight = 1.0, smoothness_weight = 50.0)
    kw = (brune_weight = brune_weight, smoothness_weight = smoothness_weight)
    f(y) = first(Resonax._objective(p, params_at(p, y); kw...))
    r = Resonax._sector_derivatives(p, x; kw...)
    rg = Resonax._sector_derivatives(p, x; kw..., hessian = false)
    v, valid = Resonax._objective(p, params_at(p, x); kw...)
    g = ForwardDiff.gradient(f, x)
    H = ForwardDiff.hessian(f, x)
    @test r.valid && valid
    @test isapprox(r.value, v; rtol = 1.0e-12)
    @test isapprox(r.chi2, chi2(p, x); rtol = 1.0e-12)
    @test isapprox(r.gradient, g; rtol = 1.0e-10)
    @test isapprox(rg.gradient, g; rtol = 1.0e-10)
    @test rg.hessian === nothing
    @test isapprox(r.hessian, H; rtol = 1.0e-9)
    @test r.hessian == transpose(r.hessian)
    return nothing
end

@testset "Sector-factored derivatives" begin
    @testset "Form coefficients match the cross-section form" begin
        rxn, datasets, _ = _optimizer_case("n14_obs")
        spec = Problem(rxn, datasets).spec
        rng = Random.MersenneTwister(3)
        n_tr = length(spec.transitions)
        t = randn(rng, ComplexF64, n_tr)
        tt = randn(rng, ComplexF64, n_tr)
        inter_idx = Resonax._interference_transitions(spec)
        coeffs = Resonax._interference_power_coefficients(spec)
        for (k_in, η) in ((0.7, 0.4), (0.7 + 0.01im, 0.4 - 0.02im))
            for tables in (Resonax._angular_tables(spec, 70.0, 1), Resonax._window_tables(spec, 70.0, 3.0, 1))
                nuc = Resonax._nuclear_transitions(spec, 1)
                ref = Resonax._cross_section_form(spec, tables, t, tt, k_in, η, 1; nuc_idx = nuc, inter_coeffs = coeffs)
                geom, r, u, v = Resonax._form_terms(spec, tables, k_in, η, 1, inter_idx, coeffs)
                form = geom * (transpose(t[nuc]) * tables.nuclear * tt[nuc] + r - (sum(u .* tt[inter_idx]) - sum(v .* t[inter_idx])) / 2im)
                # Same arithmetic in another order: agreement to rounding.
                @test isapprox(form, ref; rtol = 1.0e-12)
            end
        end
    end

    @testset "Small LU factorization" begin
        rng = Random.MersenneTwister(7)
        for n in (1, 2, 5, 9), T in (Float64, ComplexF64)
            A = randn(rng, T, n, n)
            n > 1 && (A[1, 1] = 0)   # force a row swap
            B = randn(rng, T, n, 3)
            F = copy(A)
            piv = zeros(Int, n)
            Resonax._small_lu!(F, piv, n)
            X = Resonax._small_lu_solve!(F, piv, copy(B), n, 3)
            Ai = Resonax._small_lu_inv!(similar(A), F, piv, n)
            # Partial pivoting is backward stable: the error is a small multiple of
            # cond(A) eps. The bound 1e-12 cond(A) has a margin of more than 100.
            tol = 1.0e-12 * cond(A)
            @test isapprox(X, A \ B; rtol = tol)
            @test isapprox(Ai, inv(A); rtol = tol)
        end
    end

    @testset "Unified response reproduces the forward transition blocks" begin
        rxn, datasets, info = _optimizer_case("n14_obs")
        for p in (Problem(rxn, datasets), Problem(rxn, datasets; fold = :quadrature, quadrature_points = 4))
            spec = p.spec
            x = Float64.(info["fit"]["x"])
            params = params_at(p, x)
            ws = Resonax._DerivWorkspace(p)
            Resonax._sector_derivatives!(ws, x; brune_weight = 1.0, smoothness_weight = 50.0, gradient = false, hessian = false)
            for gw in ws.groups
                lin = gw.lin
                n_node = Resonax._node_count(lin.nodes)
                for (s, blk) in enumerate(ws.blocks)
                    t_ref, tt_ref = Resonax._sector_node_t(spec, s, blk, params.sectors[s], lin.nodes, 1:n_node)
                    rows = [tr - first(blk.tr_range) + 1 for tr in blk.used_tr]
                    # Level-space solve against the forward route (Brune, level or
                    # channel): the same algebra, so agreement to rounding.
                    @test isapprox(gw.t[blk.used_tr, :], t_ref[rows, :]; rtol = 1.0e-11, atol = 1.0e-13)
                    @test isapprox(gw.tt[blk.used_tr, :], tt_ref[rows, :]; rtol = 1.0e-11, atol = 1.0e-13)
                end
            end
        end
    end

    @testset "Smoothness penalty derivatives" begin
        rxn, datasets, info = _optimizer_case("n14_obs")
        p = Problem(rxn, datasets)
        @test !isempty(p.smoothness_specs)
        x = Float64.(info["fit"]["x"]) .+ 0.02 .* p.scale
        params = params_at(p, x)
        for (s, blk) in enumerate(Resonax._sector_blocks(p))
            own = [i for (i, sm) in enumerate(p.smoothness_specs) if sm.sector_index == s]
            isempty(own) && continue
            first_bg = blk.n_lvl + blk.n_ch * blk.n_lvl
            bg = findall(>(first_bg), blk.local_index)
            isempty(bg) && continue
            bl = blk.local_index[bg]
            sm, arr = p.smoothness_specs[own], p.smoothness_arrays[own]
            function f(θ)
                sector = Resonax._sector_with(params.sectors[s], bl, θ)
                return first(background_smoothness_penalty(p.spec, Resonax._params_with_sector(params, s, sector), sm, arr, 50.0))
            end
            θ = x[blk.x_index[bg]]
            g, H = Resonax._smoothness_derivatives(p.spec, params.sectors[s], s, bl, sm, arr, 50.0; hessian = true)
            g2, H2 = Resonax._smoothness_derivatives(p.spec, params.sectors[s], s, bl, sm, arr, 50.0; hessian = false)
            # Analytic eigen-derivatives (Daleckii-Krein) against ForwardDiff: measured
            # <= 3e-15 relative on 18F. The tolerance 1e-10 allows for close
            # eigenvalues, where the divided differences lose digits.
            @test isapprox(g, ForwardDiff.gradient(f, θ); rtol = 1.0e-10)
            @test isapprox(H, ForwardDiff.hessian(f, θ); rtol = 1.0e-10)
            @test g2 == g && H2 === nothing
        end
    end

    @testset "Workspace reuse and value-only mode" begin
        rxn, datasets, info = _optimizer_case("n14_obs")
        p = Problem(rxn, datasets)
        kw = (brune_weight = 1.0, smoothness_weight = 50.0)
        x1 = Float64.(info["fit"]["x"])
        x2 = x1 .+ 0.05 .* p.scale
        ws = Resonax._DerivWorkspace(p)
        for x in (x1, x2, x1)
            r = Resonax._sector_derivatives!(ws, x; kw...)
            fresh = Resonax._sector_derivatives(p, x; kw...)
            # The same arithmetic on reused buffers: equal to the last bit, except
            # for the order of the batched sums (measured <= 1e-15 relative).
            @test r.value == fresh.value
            @test isapprox(r.gradient, fresh.gradient; rtol = 1.0e-13)
            @test isapprox(r.hessian, fresh.hessian; rtol = 1.0e-13)
            v = Resonax._sector_derivatives!(ws, x; kw..., gradient = false, hessian = false)
            @test v.value == r.value && v.chi2 == r.chi2
            @test v.gradient === nothing && v.hessian === nothing
            @test isapprox(v.chi2, chi2(p, x); rtol = 1.0e-12)
        end
        @test_throws ArgumentError Resonax._sector_derivatives!(ws, x1; kw..., gradient = false)
    end

    @testset "Thread helpers" begin
        # Each index is visited exactly once, for every size and thread count.
        for n in (0, 1, 15, 16, 33, 1000)
            hits = zeros(Int, n)
            Resonax._foreach_chunk(n; min_chunk = 4) do range
                for i in range
                    hits[i] += 1
                end
            end
            @test all(==(1), hits)
        end
        order = [3, 1, 4, 2]
        seen = zeros(Int, 4)
        Resonax._foreach_task(i -> (seen[i] += 1), order)
        @test all(==(1), seen)
        Resonax._foreach_task(i -> error("not called"), Int[])
    end

    @testset "Threads do not change the results" begin
        # The value and the gradient of a 3-sector problem on 2 threads must equal the
        # results on this process to the last bit: each sector writes only its own
        # buffers, and every sum keeps its order.
        dir = joinpath(@__DIR__, "fixtures", "optimizer", "n14_obs")
        script = """
        using JSON, Resonax
        dir = $(repr(dir))
        info = JSON.parsefile(joinpath(dir, "problem.json"))
        rxn = Resonax.reaction_from_file(joinpath(dir, "start_reaction.json"); zero_based = true)
        files = sort(filter(f -> startswith(f, "dataset_"), readdir(dir)); by = f -> parse(Int, f[9:(end - 5)]))
        p = Problem(rxn, [Resonax.dataset_from_file(joinpath(dir, f); zero_based = true) for f in files])
        x = Float64.(info["fit"]["x"]) .+ 0.05 .* p.scale
        r = Resonax._sector_derivatives(p, x; brune_weight = 1.0, smoothness_weight = 50.0, hessian = false)
        v = Resonax._sector_derivatives(p, x; brune_weight = 1.0, smoothness_weight = 50.0, gradient = false, hessian = false)
        println(Threads.nthreads())
        println(join(bitstring.(vcat(v.value, r.value, r.gradient)), " "))
        """
        cmd = `$(Base.julia_cmd()) --threads=2 --project=$(Base.active_project()) --startup-file=no -e $(script)`
        lines = split(readchomp(cmd), '\n')
        rxn, datasets, info = _optimizer_case("n14_obs")
        p = Problem(rxn, datasets)
        x = Float64.(info["fit"]["x"]) .+ 0.05 .* p.scale
        r = Resonax._sector_derivatives(p, x; brune_weight = 1.0, smoothness_weight = 50.0, hessian = false)
        v = Resonax._sector_derivatives(p, x; brune_weight = 1.0, smoothness_weight = 50.0, gradient = false, hessian = false)
        @test strip(lines[end - 1]) == "2"
        @test split(lines[end]) == bitstring.(vcat(v.value, r.value, r.gradient))
    end

    @testset "Gate 3 cases: $(case)" for case in ("c12_obs", "a4_4lvl", "n14_obs")
        rxn, datasets, info = _optimizer_case(case)
        p = Problem(rxn, datasets)
        x = Float64.(info["fit"]["x"]) .+ 0.05 .* p.scale
        _check_against_forwarddiff(p, x)
    end

    @testset "Other data groups" begin
        rxn, datasets, info = _optimizer_case("n14_obs")
        x = Float64.(info["fit"]["x"]) .- 0.03 .* Problem(rxn, datasets).scale
        d1, d2 = datasets[1], datasets[2]
        window = Resolution(energy_sigma_mev = 0.01, angle_half_width_deg = 4.0)
        kernel = Resolution(energy_sigma_mev = 0.01, angle_sigma_deg = 2.0, correlation = 0.3)
        with_res(d, res) = Dataset(d.energies_mev, d.theta_deg; values = d.values, sigma = d.sigma, resolution = res, unit = d.unit, exit_pair = d.exit_pair, label = d.label)
        cases = [
            "quadrature fold" => Problem(rxn, datasets; fold = :quadrature, quadrature_points = 6),
            "acceptance window, analytic" => Problem(rxn, [with_res(d1, window), with_res(d2, window)]),
            "acceptance window, quadrature" => Problem(rxn, [with_res(d1, window)]; fold = :quadrature, quadrature_points = 4),
            "correlated kernel, quadrature" => Problem(rxn, [with_res(d1, kernel)]; fold = :quadrature, kernel_points = 3),
            "correlated kernel, analytic" => Problem(rxn, [with_res(d1, kernel)]; fold_options = AnalyticFoldOptions(kernel_angle_points = 3)),
            "unfolded, acceptance" => Problem(rxn, [with_res(d1, Resolution(angle_half_width_deg = 4.0))]),
            "unfolded batch" => Problem(rxn, [with_res(d1, nothing), with_res(d2, nothing)]),
        ]
        for (name, p) in cases
            @testset "$(name)" begin
                _check_against_forwarddiff(p, x)
            end
        end
    end

    @testset "Two exit pairs (AZURE2 inelastic fit)" begin
        fix_dir = joinpath(@__DIR__, "fixtures", "azure2", "inelastic_fit")
        start = Resonax.reaction_from_file(joinpath(fix_dir, "start.json"); zero_based = true)
        datasets = [d for (d, _) in load_azr_fit_segments(fix_dir)]
        rxn = with_default_constraints(with_background(start, datasets), datasets)
        p = Problem(rxn, datasets)
        _check_against_forwarddiff(p, p.x0 .+ 0.1 .* p.scale)
    end

    @testset "Domain rejection" begin
        rxn, datasets, _ = _optimizer_case("n14_obs")
        p = Problem(rxn, datasets)
        # Large amplitudes in the two-level 3/2+ sector make Brune's N indefinite.
        x = copy(p.x0)
        for (i, name) in enumerate(p.names)
            startswith(name, "3/2+") && contains(name, "width") && (x[i] *= 40.0)
        end
        @test !isfinite(brune_log_det(p.spec, params_at(p, x)))
        r = Resonax._sector_derivatives(p, x; brune_weight = 1.0, smoothness_weight = 50.0)
        @test !r.valid
        @test r.value == Inf
        @test r.gradient === nothing && r.hessian === nothing
    end
end
