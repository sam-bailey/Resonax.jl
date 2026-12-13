# Time the fit objective, its gradient and its Hessian on the 18F start point.
#
# Run from the package root:
#
#     julia --project=. benchmark/derivatives.jl [--repeats N] [--json PATH]
#
# The script builds the 18F problem of `test/fixtures/f18_start` (all levels free,
# default constraints, analytic fold). It gives, for each of the three evaluations,
# the time of the first call (compilation included), the median wall time and CPU
# time of `N` warm calls, and the allocations. It also gives the peak resident set
# size (RSS) and the cost ratios that set the Hessian-refresh policy of the solver.
# A directional finite-difference check confirms that the derivatives are consistent.
#
# The tests do not run this script: the times depend on the machine.

using JSON
using LinearAlgebra
using Resonax

include(joinpath(@__DIR__, "..", "test", "oracle", "azure2_fixtures.jl"))

const START_REACTION = joinpath(@__DIR__, "..", "test", "fixtures", "f18_start", "start_reaction.json")
const WEIGHTS = (brune_weight = 1.0, smoothness_weight = 50.0)

function parse_args(args)
    repeats, json_path = 5, nothing
    i = 1
    while i <= length(args)
        if args[i] == "--repeats"
            repeats = parse(Int, args[i + 1])
            i += 2
        elseif args[i] == "--json"
            json_path = args[i + 1]
            i += 2
        else
            error("unknown argument $(args[i])")
        end
    end
    return repeats, json_path
end

function f18_problem()
    datasets = f18_load_datasets()
    rx = Resonax.reaction_from_file(START_REACTION; zero_based = true)
    levels = [
        l.kind === :background ? l :
            Level(l.jpi, l.energy_mev, l.widths; fixed = false, kind = l.kind, energy_range = l.energy_range, width_max = l.width_max)
            for l in rx.levels
    ]
    rx = Reaction(
        rx.channel_radius_fm, rx.separation_energy_mev;
        channels = rx.channels, levels = levels, boundary_conditions = rx.boundary_conditions,
        parameters = rx.parameters, backgrounds = rx.backgrounds,
    )
    return Problem(with_default_constraints(rx, datasets), datasets)
end

cpu_seconds() = ccall(:clock, Clong, ()) / 1.0e6   # CLOCKS_PER_SEC is 10^6 on POSIX
peak_rss_mib() = Sys.maxrss() / 2^20

median_of(v) = (s = sort(v); n = length(s); isodd(n) ? s[(n + 1) ÷ 2] : (s[n ÷ 2] + s[n ÷ 2 + 1]) / 2)

function time_mode(f, repeats)
    t_first = @elapsed f()
    wall, cpu, bytes = Float64[], Float64[], Int[]
    for _ in 1:repeats
        GC.gc()
        c0 = cpu_seconds()
        stats = @timed f()
        push!(cpu, cpu_seconds() - c0)
        push!(wall, stats.time)
        push!(bytes, stats.bytes)
    end
    return (first_s = t_first, wall_s = median_of(wall), cpu_s = median_of(cpu), alloc_mib = median_of(bytes) / 2^20)
end

function main(args)
    repeats, json_path = parse_args(args)
    t_build = @elapsed p = f18_problem()
    x = p.x0
    t_ws = @elapsed ws = Resonax._DerivWorkspace(p)
    n_data = sum(length(g.values) for g in p.groups)
    println("18F start point: $(n_free(p)) free parameters, $(n_data) data points, $(length(p.groups)) data groups")
    println("Julia $(VERSION), $(Sys.CPU_THREADS) CPU threads, BLAS threads $(BLAS.get_num_threads())")
    println("problem build $(round(t_build; digits = 2)) s, workspace $(round(t_ws; digits = 3)) s")

    modes = [
        "chi2 (generic forward)" => () -> chi2(p, x),
        "value" => () -> Resonax._sector_derivatives!(ws, x; WEIGHTS..., gradient = false, hessian = false),
        "gradient" => () -> Resonax._sector_derivatives!(ws, x; WEIGHTS..., hessian = false),
        "hessian" => () -> Resonax._sector_derivatives!(ws, x; WEIGHTS...),
    ]
    results = Dict{String, Any}()
    println()
    println(rpad("evaluation", 24), lpad("first s", 10), lpad("wall s", 10), lpad("cpu s", 10), lpad("alloc MiB", 12))
    for (name, f) in modes
        r = time_mode(f, repeats)
        results[name] = r
        println(
            rpad(name, 24), lpad(round(r.first_s; digits = 2), 10), lpad(round(r.wall_s; digits = 4), 10),
            lpad(round(r.cpu_s; digits = 4), 10), lpad(round(r.alloc_mib; digits = 1), 12),
        )
    end
    tv, tg, th = results["value"].wall_s, results["gradient"].wall_s, results["hessian"].wall_s
    ratios = (gradient_over_value = tg / tv, hessian_over_gradient = th / tg, hessian_over_value = th / tv)
    println()
    println(
        "cost ratios: gradient/value $(round(ratios.gradient_over_value; digits = 2)), ",
        "hessian/gradient $(round(ratios.hessian_over_gradient; digits = 2)), ",
        "hessian/value $(round(ratios.hessian_over_value; digits = 2))"
    )
    rss = peak_rss_mib()
    println("peak RSS $(round(rss; digits = 0)) MiB")

    # Directional check: central differences of the value along a scaled random
    # direction v give g·v, and central differences of the gradient give H v. The
    # step 1e-5 (in units of the parameter scales) keeps both the truncation error and
    # the rounding error near 1e-7 relative.
    r = Resonax._sector_derivatives!(ws, x; WEIGHTS...)
    v = p.scale .* normalize!(sin.(1:length(x)))
    h = 1.0e-5
    fp = Resonax._sector_derivatives!(ws, x .+ h .* v; WEIGHTS..., hessian = false)
    fm = Resonax._sector_derivatives!(ws, x .- h .* v; WEIGHTS..., hessian = false)
    gv_fd = (fp.value - fm.value) / (2h)
    Hv_fd = (fp.gradient .- fm.gradient) ./ (2h)
    gv_err = abs(dot(r.gradient, v) - gv_fd) / abs(gv_fd)
    Hv_err = norm(r.hessian * v .- Hv_fd) / norm(Hv_fd)
    println("finite-difference check: g·v relative error $(round(gv_err; sigdigits = 2)), H v relative error $(round(Hv_err; sigdigits = 2))")

    if json_path !== nothing
        out = Dict(
            "julia" => string(VERSION), "cpu_threads" => Sys.CPU_THREADS, "blas_threads" => BLAS.get_num_threads(),
            "n_free" => n_free(p), "n_data" => n_data, "repeats" => repeats,
            "timings" => Dict(k => Dict(pairs(v)) for (k, v) in results),
            "ratios" => Dict(pairs(ratios)), "peak_rss_mib" => rss,
            "fd_check" => Dict("gv_rel" => gv_err, "Hv_rel" => Hv_err),
        )
        open(json_path, "w") do io
            JSON.print(io, out, 2)
        end
        println("wrote $(json_path)")
    end
    return nothing
end

main(ARGS)
