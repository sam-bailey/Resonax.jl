# Record how accurate AZURE2's GSL Coulomb functions are at each row of a fixture.
#
# Usage:
#   julia --project=tools/azure2/gsl -e 'using Pkg; Pkg.instantiate()'
#   julia --project=tools/azure2/gsl tools/azure2/gsl/gsl_coulomb_check.jl <case>...
#
# AZURE2 runs with --gsl-coul (its native Coulomb code crashes on our inputs).
# gsl_sf_coulomb_wave_FG_e loses accuracy in some (rho, eta) regions: for example
# p + 14N at a = 4 fm, rho > 1.2 gives errors of 0.6 % to 5 % in P. Resonax computes
# Coulomb functions with Arblib, so the difference there is an AZURE2 error.
#
# For each row of each AZUREOut file, the script compares GSL with Resonax over the
# open channels and stores max(|dP/P|, |dS|, |dphi|) in gsl_coulomb_check.json.
# The AZURE2 gates use this value as the tolerance floor for that row.

using GSL
using JSON
using Resonax

include(joinpath(@__DIR__, "..", "..", "..", "test", "oracle", "azure2_fixtures.jl"))

const LOADERS = Dict(
    "12c_pg" => load_12c_pg_reaction,
    "14n_p" => load_14n_p_reaction,
    "multi_pair_synthetic" => load_multi_pair_synthetic_reaction,
)

function fg_gsl(rho, eta, ell)
    f, fp, g, gp = (Ref(GSL.gsl_sf_result(0.0, 0.0)) for _ in 1:4)
    exp_f, exp_g = Ref(0.0), Ref(0.0)
    GSL.C.sf_coulomb_wave_FG_e(eta, rho, Float64(ell), 0, f, fp, g, gp, exp_f, exp_g)
    a, b = exp(exp_f[]), exp(exp_g[])
    return f[].val * a, g[].val * b, fp[].val * a, gp[].val * b
end

fg_resonax(rho, eta, ell) = Tuple(x[1] for x in coulomb_functions(rho, eta, Float64(ell), 1))

function p_s_phi((f, g, fp, gp), rho)
    d = f^2 + g^2
    return rho / d, rho * (f * fp + g * gp) / d, atan(f, g)
end

"Max of |dP/P|, |dS| and |dphi| between GSL and Resonax over the open channels at entrance energy `e`."
function gsl_deviation(rxn::Reaction, e::Float64)
    dev = 0.0
    for ch in rxn.channels
        e_ch = e + rxn.separation_energy_mev - Resonax.effective_separation_energy(ch.pair, rxn)
        e_ch > 0 || continue
        radius = Resonax.effective_channel_radius(ch.pair, rxn)
        c = open_channel_coordinates(Resonax._channel_frame_spec(ch.pair), [e_ch], [radius])
        rho, eta = c.rho[1, 1], c.eta[1]
        pg = p_s_phi(fg_gsl(rho, eta, ch.ell), rho)
        pr = p_s_phi(fg_resonax(rho, eta, ch.ell), rho)
        dev = max(dev, abs(pg[1] / pr[1] - 1), abs(pg[2] - pr[2]), abs(pg[3] - pr[3]))
    end
    return dev
end

function check_case(case::AbstractString)
    dir = joinpath(@__DIR__, "..", "..", "..", "test", "fixtures", "azure2", case)
    rxn = LOADERS[case]()
    out = Dict{String, Any}()
    for f in sort(readdir(joinpath(dir, "output")))
        occursin(r"^AZUREOut_aa=1_R=\d+\.(out|extrap)$", f) || continue
        sections = _split_blank_sections(read(joinpath(dir, "output", f), String))
        out[f] = [[gsl_deviation(rxn, e) for e in _read_azr_matrix(s)[:, 1]] for s in sections]
    end
    result = Dict(
        "description" => "Per row: max(|dP/P|, |dS|, |dphi|) of GSL against Resonax (Arblib) Coulomb functions over the open channels. Written by tools/azure2/gsl/gsl_coulomb_check.jl.",
        "deviation_by_file" => out,
    )
    open(joinpath(dir, "gsl_coulomb_check.json"), "w") do io
        JSON.print(io, result, 2)
    end
    n_rows = sum(length(r) for v in values(out) for r in v)
    n_bad = sum(count(>(1.0e-8), r) for v in values(out) for r in v)
    println("$(case): $(n_rows) rows, $(n_bad) with GSL deviation > 1e-8")
    return nothing
end

foreach(check_case, ARGS)
