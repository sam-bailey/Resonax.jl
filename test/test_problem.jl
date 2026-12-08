using ForwardDiff
using JSON
using Resonax
using Test

const _OPT_FIXTURES = joinpath(@__DIR__, "fixtures", "optimizer")
const _OPT_CASES = ("c12_obs", "a4_4lvl", "n14_obs")

function _load_optimizer_case(case::AbstractString; kwargs...)
    dir = joinpath(_OPT_FIXTURES, case)
    info = JSON.parsefile(joinpath(dir, "problem.json"))
    rxn = Resonax.reaction_from_file(joinpath(dir, "start_reaction.json"); zero_based = true)
    files = sort(filter(f -> startswith(f, "dataset_"), readdir(dir)); by = f -> parse(Int, f[9:(end - 5)]))
    datasets = [Resonax.dataset_from_file(joinpath(dir, f); zero_based = true) for f in files]
    return Problem(rxn, datasets; fold = Symbol(info["fold"]), kwargs...), info, rxn, datasets
end

@testset "Problem layer" begin
    problems = Dict(case => _load_optimizer_case(case) for case in _OPT_CASES)

    @testset "Parity with the jaxrmat prototype: $(case)" for case in _OPT_CASES
        p, info, _, _ = problems[case]
        # The parameter layout and its metadata are setup arithmetic: they must agree exactly.
        @test p.names == String.(info["names"])
        @test p.x0 == Float64.(info["x0"])
        @test p.lower == Float64.(info["lower"])
        @test p.upper == Float64.(info["upper"])
        @test p.scale == Float64.(info["scale"])
        @test n_points(p) == info["n_points"]
        @test dof(p) == info["dof"]
        # Chi-squared and predictions: measured agreement is <= 1e-11 relative. The
        # tolerance 1e-9 leaves room for platform differences in libm and BLAS.
        @test isapprox(chi2(p), info["chi2_x0"]; rtol = 1.0e-9)
        x_fit = Float64.(info["fit"]["x"])
        @test isapprox(chi2(p, x_fit), info["fit"]["chi2"]; rtol = 1.0e-9)
        for (pred, ref) in zip(predict(p), info["predict_x0"])
            @test isapprox(pred, Float64.(ref); rtol = 1.0e-9)
        end
        # log det N is near 0 for these cases, so compare with an absolute tolerance.
        @test isapprox(brune_log_det(p.spec, params_at(p, p.x0)), info["brune_log_det_x0"]; atol = 1.0e-12)
    end

    @testset "Analytic fold self-check at the prototype end points" begin
        for case in ("a4_4lvl", "n14_obs")
            p, info, _, _ = problems[case]
            diags = fold_diagnostics(p, Float64.(info["fit"]["x"]))
            @test !isempty(diags)
            @test all(d -> d.poles_found == d.poles_expected, diags)
            @test all(d -> d.remainder_tail < 1.0e-6, diags)
        end
        # 12C has no energy resolution, so it has no analytic fold group.
        @test isempty(fold_diagnostics(problems["c12_obs"][1]))
    end

    @testset "Flat parameter layout" begin
        p = problems["n14_obs"][1]
        params = params_at(p, p.x0)
        @test params isa Params{Float64}
        @test Resonax._flatten(params) == Resonax._flatten(p.params0)
        x = p.x0 .+ 0.01 .* p.scale
        @test Resonax._flatten(params_at(p, x))[p.free_index] == x
        dual = params_at(p, ForwardDiff.Dual.(x, 1.0))
        @test eltype(dual.sectors[1].energies_mev) <: ForwardDiff.Dual
        @test_throws DimensionMismatch params_at(p, x[1:(end - 1)])
    end

    @testset "Gradient against central finite differences" begin
        p, info, _, _ = problems["n14_obs"]
        x = Float64.(info["fit"]["x"]) .+ 0.1 .* p.scale
        value, grad = value_and_gradient(p, x)
        @test value ≈ chi2(p, x) rtol = 1.0e-14
        # Step of 1e-4 scale units: the central difference error is O(h^2) ~ 1e-8 of the
        # curvature, well inside rtol 1e-5 for every component.
        for i in 1:n_free(p)
            h = 1.0e-4 * p.scale[i]
            xp = copy(x)
            xm = copy(x)
            xp[i] += h
            xm[i] -= h
            fd = (chi2(p, xp) - chi2(p, xm)) / (2h)
            @test isapprox(grad[i], fd; rtol = 1.0e-5, atol = 1.0e-6 * max(1.0, abs(value)))
        end
    end

    @testset "Residuals, report and units" begin
        p, _, rxn, datasets = problems["a4_4lvl"]
        r = residuals(p)
        @test length(r) == n_points(p)
        @test sum(abs2, r) ≈ chi2(p) rtol = 1.0e-12
        rep = report(p)
        @test rep.chi2 ≈ chi2(p) rtol = 1.0e-12
        @test rep.dof == dof(p)
        @test reduced_chi2(rep) ≈ rep.chi2 / rep.dof
        @test length(rep.per_dataset) == length(datasets)
        @test sum(last(x).chi2 for x in rep.per_dataset) ≈ rep.chi2 rtol = 1.0e-12
        @test rep.pulls ≈ r rtol = 1.0e-12
        @test contains(sprint(show, MIME"text/plain"(), rep), "chi2/dof")

        # The same data in millibarn: the predictions scale by 1000 and chi-squared stays.
        mb = [
            Dataset(
                d.energies_mev, d.theta_deg;
                values = 1.0e3 .* d.values, sigma = 1.0e3 .* d.sigma,
                resolution = d.resolution, unit = :millibarn, exit_pair = d.exit_pair, label = d.label,
            ) for d in datasets
        ]
        p_mb = Problem(rxn, mb)
        @test chi2(p_mb) ≈ chi2(p) rtol = 1.0e-12
        @test predict(p_mb)[1] ≈ 1.0e3 .* predict(p)[1] rtol = 1.0e-12
    end

    @testset "Data groups" begin
        # Three unfolded 12C datasets share one T-matrix pass.
        p12 = problems["c12_obs"][1]
        @test length(p12.groups) == 1
        @test p12.groups[1].fold isa UnfoldedBatch
        # A merged analytic-fold group predicts the same as one problem per dataset.
        p, _, rxn, datasets = problems["a4_4lvl"]
        @test all(g -> g.fold isa Resonax.AnalyticFold, p.groups)
        single = [predict(Problem(rxn, [d]))[1] for d in datasets]
        # Each window has its own remainder nodes; the remainder tail is < 1e-11, so the
        # predictions agree to about 1e-9 relative.
        for (a, b) in zip(predict(p), single)
            @test isapprox(a, b; rtol = 1.0e-8)
        end
        # Quadrature folds the same data with Gauss-Hermite nodes. It converges slowly
        # on the narrow A4 structure at 160 deg: chi-squared is 27161, 29991 and 27540
        # with 8, 40 and 200 nodes, against 27512 analytic. With 200 nodes the total
        # agrees to 6.9e-4 (measured), so the tolerance is 2e-3.
        pq = Problem(rxn, datasets; fold = :quadrature, quadrature_points = 200)
        @test all(g -> g.fold isa EnergyConvolution, pq.groups)
        @test isapprox(chi2(pq), chi2(p); rtol = 2.0e-3)
    end

    @testset "reaction_at round trip" begin
        p, info, _, datasets = problems["n14_obs"]
        x = Float64.(info["fit"]["x"])
        rx_obs = reaction_at(p, x)
        @test rx_obs.parameters === :observed
        @test rx_obs.boundary_conditions == boundary_conditions(p)
        p2 = Problem(rx_obs, datasets)
        # to_observed recomputes the observed parameters from the formal ones: the
        # round trip is exact to about 1e-12 in the parameters.
        @test isapprox(chi2(p2), chi2(p, x); rtol = 1.0e-8)
        rx_formal = reaction_at(p, x; parameters = :formal)
        @test rx_formal.parameters === :formal
        @test isapprox(chi2(Problem(rx_formal, datasets)), chi2(p, x); rtol = 1.0e-8)
    end

    @testset "Fit objective" begin
        p, info, _, _ = problems["n14_obs"]
        params = params_at(p, p.x0)
        v0, ok0 = Resonax._objective(p, params; brune_weight = 0.0, smoothness_weight = 0.0)
        @test ok0
        @test v0 ≈ chi2(p) rtol = 1.0e-14
        v, ok = Resonax._objective(p, params; brune_weight = 1.0, smoothness_weight = 50.0)
        @test ok
        pen = info["smoothness_penalty_x0"]["50.0"][1]
        expected = info["chi2_x0"] - info["brune_log_det_x0"] + pen
        @test isapprox(v, expected; rtol = 1.0e-9)
        # The objective differentiates under nested Dual numbers.
        f(x) = first(Resonax._objective(p, params_at(p, x); brune_weight = 1.0, smoothness_weight = 50.0))
        h = ForwardDiff.hessian(f, p.x0)
        @test all(isfinite, h)
        @test isapprox(h, transpose(h); rtol = 1.0e-10)
    end

    @testset "Argument checks" begin
        p, _, rxn, datasets = problems["n14_obs"]
        @test_throws ArgumentError Problem(rxn, Dataset[])
        @test_throws ArgumentError Problem(rxn, datasets; fold = :spline)
        d = datasets[1]
        bad = Dataset(d.energies_mev, d.theta_deg; values = d.values, sigma = d.sigma, exit_pair = 2)
        @test_throws ArgumentError Problem(rxn, [bad])
        novals = Dataset(d.energies_mev, d.theta_deg; resolution = d.resolution)
        pn = Problem(rxn, [novals])
        @test_throws ArgumentError chi2(pn)
        @test length(predict(pn)[1]) == n_points(novals)
        @test contains(sprint(show, p), "free parameters")
    end
end
