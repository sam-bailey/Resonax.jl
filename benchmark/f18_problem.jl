# The 18F problem of the Gate 3 benchmark: the start reaction of
# `test/fixtures/f18_start` with all levels free, the default constraints and the
# thesis datasets with the analytic fold. It matches `_build_f18_problem` of the
# prototype benchmark (see `test/fixtures/f18_start/NOTICE.md`).

include(joinpath(@__DIR__, "..", "test", "oracle", "azure2_fixtures.jl"))

const START_REACTION = joinpath(@__DIR__, "..", "test", "fixtures", "f18_start", "start_reaction.json")

cpu_seconds() = ccall(:clock, Clong, ()) / 1.0e6   # CLOCKS_PER_SEC is 10^6 on POSIX
peak_rss_mib() = Sys.maxrss() / 2^20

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
