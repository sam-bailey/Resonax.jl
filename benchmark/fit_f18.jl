# Fit the 18F problem from its start point and check Gate 3.
#
# Run from the package root, in a new Julia session:
#
#     julia --project=. --threads=auto benchmark/fit_f18.jl [--max-iterations N] [--no-warm] [--json PATH]
#
# `--threads=auto` lets the fit use all cores (the gate is wall time).
# The script gives the time from the start of the session to the end of the first fit
# (package load, problem build, compilation and fit), then the wall time and CPU
# time of a second, warm fit. It checks the Gate 3 items of the 18F `joint_fit` at
# the end point of the warm fit (or of the first fit with `--no-warm`):
#
# - chi2 <= 2338.85, the end point of a 1180-iteration BFGS fit in the prototype;
# - 24/24 poles, remainder tail < 1e-6 and a positive-definite Brune matrix;
# - less than 15 s wall time for the warm fit (threads count: the gate is wall time).
#
# It also reports the number of iterations and the peak resident set size (RSS). Gate 3
# has no limit on either: the iterations matter only through the time.
# The tests do not run this script: the times depend on the machine.

const T_SESSION = time()

using JSON
using LinearAlgebra
using Resonax

include(joinpath(@__DIR__, "f18_problem.jl"))

const CHI2_GATE = 2338.85
const POLES_EXPECTED = 24
const WALL_GATE_S = 15.0

function parse_args(args)
    max_iterations, warm, json_path = 3000, true, nothing
    i = 1
    while i <= length(args)
        if args[i] == "--max-iterations"
            max_iterations = parse(Int, args[i + 1])
            i += 2
        elseif args[i] == "--no-warm"
            warm = false
            i += 1
        elseif args[i] == "--json"
            json_path = args[i + 1]
            i += 2
        else
            error("unknown argument $(args[i])")
        end
    end
    return max_iterations, warm, json_path
end

function timed_fit(p, max_iterations)
    c0 = cpu_seconds()
    t0 = time()
    r = fit(p; max_iterations = max_iterations)
    return r, time() - t0, cpu_seconds() - c0
end

function main(args)
    max_iterations, warm, json_path = parse_args(args)
    t_load = time() - T_SESSION
    p = f18_problem()
    r1, wall1, cpu1 = timed_fit(p, max_iterations)
    t_first = time() - T_SESSION
    println("threads: $(Threads.nthreads()) Julia, $(BLAS.get_num_threads()) BLAS")
    println("18F: $(n_free(p)) free parameters, $(sum(length(g.values) for g in p.groups)) data points, start chi2 $(round(chi2(p); digits = 2))")
    println("session start to end of first fit: $(round(t_first; digits = 1)) s (package load $(round(t_load; digits = 1)) s, first fit $(round(wall1; digits = 1)) s)")
    r, wall, cpu = r1, wall1, cpu1
    if warm
        r, wall, cpu = timed_fit(p, max_iterations)
        println("warm fit: $(round(wall; digits = 2)) s wall, $(round(cpu; digits = 2)) s CPU")
    end
    show(stdout, MIME"text/plain"(), r)
    println()

    diags = fold_diagnostics(p, r.x)
    poles = sum(d.poles_found for d in diags)
    tail = maximum(d.remainder_tail for d in diags)
    brune_ok = isfinite(brune_log_det(p.spec, params_at(p, r.x)))
    checks = [
        "chi2 <= $(CHI2_GATE)" => r.chi2 <= CHI2_GATE,
        "$(POLES_EXPECTED)/$(POLES_EXPECTED) poles" => poles == POLES_EXPECTED && all(d -> d.poles_found == d.poles_expected, diags),
        "remainder tail < 1e-6" => tail < 1.0e-6,
        "Brune matrix positive definite" => brune_ok,
        "wall time < $(WALL_GATE_S) s" => wall < WALL_GATE_S,
    ]
    println()
    println("Gate 3 (18F joint_fit):")
    for (name, ok) in checks
        println("  ", ok ? "PASS" : "FAIL", "  ", name)
    end
    println("iterations $(r.iterations), Hessians $(r.hessians), wall time $(round(wall / max(r.iterations, 1); sigdigits = 3)) s per iteration (no limit)")
    rss = peak_rss_mib()
    println("peak RSS $(round(rss; digits = 0)) MiB (no limit)")

    if json_path !== nothing
        out = Dict(
            "chi2" => r.chi2, "objective" => r.objective, "iterations" => r.iterations,
            "evaluations" => r.evaluations, "hessians" => r.hessians, "converged" => r.converged,
            "message" => r.message, "wall_s" => wall, "cpu_s" => cpu, "first_fit_s" => wall1,
            "session_to_first_fit_s" => t_first, "poles_found" => poles, "remainder_tail" => tail,
            "brune_ok" => brune_ok, "peak_rss_mib" => rss, "history" => r.history,
            "checks" => Dict(name => ok for (name, ok) in checks),
        )
        open(json_path, "w") do io
            JSON.print(io, out, 2)
        end
        println("wrote $(json_path)")
    end
    return all(last, checks)
end

main(ARGS)
