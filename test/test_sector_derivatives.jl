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

    @testset "Unified response reproduces the forward transition blocks" begin
        rxn, datasets, info = _optimizer_case("n14_obs")
        for p in (Problem(rxn, datasets), Problem(rxn, datasets; fold = :quadrature, quadrature_points = 4))
            spec = p.spec
            params = params_at(p, Float64.(info["fit"]["x"]))
            for g in p.groups
                lin = Resonax._linearize(p, params, g)
                for (s, blk) in enumerate(Resonax._sector_blocks(p))
                    z = Resonax._sector_z(spec, s, params.sectors[s])
                    k = Resonax._sector_const(spec, s, params.sectors[s], lin.nodes)
                    for nd in (1, Resonax._node_count(lin.nodes))
                        t_ref, tt_ref = Resonax._sector_node_t(spec, s, blk, params.sectors[s], lin.nodes, nd:nd)
                        for inp in Resonax._eval_inputs(spec, s, blk, lin.nodes, nd)
                            v = Resonax._rowmajor(inp.c .+ inp.κ .* Resonax._resp_primal(z, k, inp).X)
                            ref = inp.target === :tt ? conj.(tt_ref[:, 1]) : t_ref[:, 1]
                            # Level-space solve against the forward route (Brune, level
                            # or channel): the same algebra, so agreement to rounding.
                            @test isapprox(v, ref; rtol = 1.0e-11, atol = 1.0e-13)
                        end
                    end
                end
            end
        end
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
