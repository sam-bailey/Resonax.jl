using JSON
using Resonax

const AZURE2_AMU_MEV = 931.494088
const AZURE2_CONVOLUTION_RANGE = 3.0

const _F18_FIXTURES_DIR = joinpath(@__DIR__, "..", "fixtures", "f18_thesis")
const _F18_PAIRS = ("14N+a0", "16O+d0", "17O+p0", "17O+p1")
const _F18_MASS_U = Dict(
    "a" => 4.00260325,
    "14N" => 14.003074,
    "d" => 2.01410178,
    "16O" => 15.99491462,
    "p" => 1.00782503,
    "17O" => 16.99913176,
)
const _F18_SEPARATION_MEV = Dict(
    "14N+a0" => 4.415,
    "16O+d0" => 7.526,
    "17O+p0" => 5.607,
    "17O+p1" => 6.4777000000000005,
)
const _F18_RADIUS_FM = Dict(
    "14N+a0" => 5.3967,
    "16O+d0" => 5.1027,
    "17O+p0" => 4.8212,
    "17O+p1" => 4.8212,
)

function _azr_block(text::AbstractString, tag::AbstractString)
    body = split(split(text, "<$(tag)>")[2], "</$(tag)>")[1]
    return [split(strip(line)) for line in split(body, '\n') if !isempty(strip(line))]
end

function _azr_jpi(twice_spin::Int, parity::Int)
    j_str = iseven(twice_spin) ? string(twice_spin ÷ 2) : "$(twice_spin)/2"
    return j_str * (parity > 0 ? "+" : "-")
end

function _read_azr_matrix(block_text::AbstractString)
    rows = Vector{Vector{Float64}}()
    for line in split(strip(block_text), '\n')
        s = strip(line)
        isempty(s) && continue
        push!(rows, Float64[parse(Float64, tok) for tok in split(s)])
    end
    m = length(rows)
    n = length(rows[1])
    mat = Matrix{Float64}(undef, m, n)
    @inbounds for j in 1:n, i in 1:m
        mat[i, j] = rows[i][j]
    end
    return mat
end

function _split_blank_sections(text::AbstractString)
    raw = split(strip(text), r"\r?\n\s*\r?\n")
    return [strip(s) for s in raw if !isempty(strip(s))]
end

function load_azr_reaction(project_dir::AbstractString)
    azrs = filter(f -> endswith(f, ".azr"), readdir(project_dir; join = true))
    length(azrs) == 1 || error("expected one .azr file in $(project_dir)")
    rows = _azr_block(read(azrs[1], String), "levels")

    width_re = r"R =\s*(\d+)\s+l =\s*(\d+)\s+s =\s*([0-9.]+).*g_int =\s*(\S+)"
    params_text = read(joinpath(project_dir, "output", "parameters.out"), String)
    printed = RegexMatch[]
    for line in split(params_text, '\n')
        found = match(width_re, line)
        found === nothing || push!(printed, found)
    end
    length(printed) == length(rows) || error("parameters.out width count differs from .azr rows")

    pairs = Dict{Int, ChannelPair}()
    channels_order = Tuple{Int, Int, Int}[]
    channels = Dict{Tuple{Int, Int, Int}, ReactionChannel}()
    level_order = Tuple{String, Float64}[]
    levels = Dict{Tuple{String, Float64}, Dict{String, Float64}}()

    for (row, pm) in zip(rows, printed)
        twice_j = round(Int, 2.0 * parse(Float64, row[1]))
        parity = parse(Int, row[2])
        energy = parse(Float64, row[3])
        pair_key = parse(Int, row[6])
        twice_spin = parse(Int, row[7])
        ell = parse(Int, row[8]) ÷ 2
        declared = (pair_key, ell, twice_spin)
        reported = (parse(Int, pm.captures[1]), parse(Int, pm.captures[2]), round(Int, 2.0 * parse(Float64, pm.captures[3])))
        declared == reported || error("parameters.out lists channel $(reported) where .azr declares $(declared)")
        g_int = parse(Float64, pm.captures[4])

        if !haskey(pairs, pair_key)
            light_z = parse(Int, row[20])
            light_m = parse(Float64, row[18]) * AZURE2_AMU_MEV
            light_jpi = _azr_jpi(round(Int, 2.0 * parse(Float64, row[13])), parse(Int, row[14]))
            heavy_z = parse(Int, row[21])
            heavy_m = parse(Float64, row[19]) * AZURE2_AMU_MEV
            heavy_jpi = _azr_jpi(round(Int, 2.0 * parse(Float64, row[15])), parse(Int, row[16]))
            sep_e = parse(Float64, row[23])
            rad_fm = parse(Float64, row[28])
            pairs[pair_key] = ChannelPair(
                Particle("light$(pair_key)", light_z, light_m, light_jpi),
                Particle("heavy$(pair_key)", heavy_z, heavy_m, heavy_jpi);
                separation_energy_mev = sep_e,
                channel_radius_fm = rad_fm,
            )
        end
        if !haskey(channels, declared)
            push!(channels_order, declared)
            channels[declared] = ReactionChannel(
                "R$(pair_key)l$(ell)s$(twice_spin)",
                pairs[pair_key],
                ell,
                "$(twice_spin)/2",
            )
        end
        jpi = "$(twice_j)/2" * (parity > 0 ? "+" : "-")
        key_lvl = (jpi, energy)
        if !haskey(levels, key_lvl)
            push!(level_order, key_lvl)
            levels[key_lvl] = Dict{String, Float64}()
        end
        levels[key_lvl][channels[declared].label] = g_int
    end

    return Reaction(
        parse(Float64, rows[1][28]),
        parse(Float64, rows[1][23]);
        channels = [channels[k] for k in channels_order],
        levels = [
            Level(jpi, e, Dict{String, Width}(k => Amplitude(v) for (k, v) in levels[(jpi, e)]))
                for (jpi, e) in level_order
        ],
    )
end

struct FoldCase
    reaction::Reaction
    exit_pair_index::Int
    theta_deg::Float64
    sigma_lab_mev::Float64
    sigma_mev::Float64
    n_points::Int
    bare_energies_mev::Vector{Float64}
    bare::Vector{Float64}
    energies_mev::Vector{Float64}
    convolved::Vector{Float64}
end

function load_fold_case(project_dir::AbstractString)
    azrs = filter(f -> endswith(f, ".azr"), readdir(project_dir; join = true))
    text = read(azrs[1], String)
    effect = only(_azr_block(text, "targetInt"))
    rows = _azr_block(text, "levels")
    exit_key = parse(Int, _azr_block(text, "segmentsTest")[1][3])
    light = parse(Float64, rows[1][18])
    heavy = parse(Float64, rows[1][19])
    out_path = joinpath(project_dir, "output", "AZUREOut_aa=1_R=$(exit_key).extrap")
    secs = _split_blank_sections(read(out_path, String))
    length(secs) == 2 || error("expected 2 sections in $(out_path)")
    bare = _read_azr_matrix(secs[1])
    conv = _read_azr_matrix(secs[2])
    sigma_lab = parse(Float64, effect[5])
    return FoldCase(
        load_azr_reaction(project_dir),
        exit_key,
        conv[1, 3],
        sigma_lab,
        sigma_lab * heavy / (light + heavy),
        parse(Int, effect[3]),
        bare[:, 1],
        bare[:, 4],
        conv[:, 1],
        conv[:, 4],
    )
end

function gaussian_fold_of_grid(grid_mev::Vector{Float64}, values::Vector{Float64}, energies_mev::Vector{Float64}, sigma_mev::Float64)
    out = Vector{Float64}(undef, length(energies_mev))
    for (i, e) in enumerate(energies_mev)
        w = exp.(-0.5 .* ((e .- grid_mev) ./ sigma_mev) .^ 2)
        out[i] = sum(w .* values) / sum(w)
    end
    return out
end

function _linear_interp(x::Float64, xs::Vector{Float64}, ys::Vector{Float64})
    x <= xs[1] && return ys[1]
    x >= xs[end] && return ys[end]
    k = clamp(searchsortedlast(xs, x), 1, length(xs) - 1)
    t = (x - xs[k]) / (xs[k + 1] - xs[k])
    return (1.0 - t) * ys[k] + t * ys[k + 1]
end

function azure2_convolution_of_grid(grid_mev::Vector{Float64}, values::Vector{Float64}, energies_mev::Vector{Float64}, sigma_mev::Float64, n_points::Int)
    step = 2.0 * AZURE2_CONVOLUTION_RANGE * sigma_mev / n_points
    offsets = Float64[AZURE2_CONVOLUTION_RANGE * sigma_mev - step * j for j in 0:(n_points - 1)]
    gauss = Float64[exp(-0.5 * (off / sigma_mev)^2) / (sqrt(2.0 * pi) * sigma_mev) for off in offsets]
    weights = Float64[(iseven(j) ? 2.0 : 4.0) for j in 0:(n_points - 1)]
    weights[1] = 1.0
    weights[end] = 1.0
    out = Vector{Float64}(undef, length(energies_mev))
    for (i, e) in enumerate(energies_mev)
        acc = 0.0
        for m in 1:n_points
            acc += _linear_interp(e + offsets[m], grid_mev, values) * gauss[m] * weights[m]
        end
        out[i] = (step / 3.0) * acc
    end
    return out
end

# Masses are the .azr values in u, so that the comparison with AZURE2 is exact.
function load_12c_pg_reaction()
    p = Particle("p", 1, 1.00728 * AZURE2_AMU_MEV, "1/2+")
    c12 = Particle("12C", 6, 12.0 * AZURE2_AMU_MEV, "0+")
    pair = ChannelPair(p, c12; threshold_mev = 0.0)
    channels = [ReactionChannel("ell$(ell)", pair, ell, "1/2") for ell in 0:4]
    levels = [
        Level("1/2-", 0.0, Dict("ell1" => Amplitude(1.2720493))),
        Level("1/2-", 20.0, Dict("ell1" => Amplitude(0.96209486))),
        Level("1/2+", 2.3682, Dict("ell0" => Amplitude(2.3903877))),
        Level("1/2+", 20.0, Dict("ell0" => Amplitude(0.91141326))),
        Level("3/2-", 3.5032, Dict("ell1" => Amplitude(0.50452055))),
        Level("3/2-", 20.0, Dict("ell1" => Amplitude(0.96209486))),
        Level("3/2+", 20.0, Dict("ell2" => Amplitude(1.1051462))),
        Level("5/2-", 20.0, Dict("ell3" => Amplitude(1.5263804))),
        Level("5/2+", 3.5453, Dict("ell2" => Amplitude(1.9367375))),
        Level("5/2+", 20.0, Dict("ell2" => Amplitude(1.1051462))),
        Level("7/2-", 20.0, Dict("ell3" => Amplitude(0.0)); fixed = true),
        Level("7/2+", 20.0, Dict("ell4" => Amplitude(0.0)); fixed = true),
    ]
    # The fixture ran with --use-brune, so the level energies and amplitudes are Brune (observed) parameters.
    return Reaction(3.6, 1.94351; channels = channels, levels = levels, parameters = :observed)
end

function load_14n_p_reaction()
    p = Particle("p", 1, 1.00728 * AZURE2_AMU_MEV, "1/2+")
    n14 = Particle("14N", 7, 14.00307 * AZURE2_AMU_MEV, "1+")
    pair = ChannelPair(p, n14; threshold_mev = 0.0)
    channels = [
        ReactionChannel("s0_12", pair, 0, "1/2"),
        ReactionChannel("s0_32", pair, 0, "3/2"),
        ReactionChannel("d_12", pair, 2, "1/2"),
    ]
    levels = [
        Level("1/2+", 8.5, Dict("s0_12" => Amplitude(0.34896734))),
        Level("3/2+", 9.0, Dict("s0_32" => Amplitude(0.20439685), "d_12" => Amplitude(0.81148637))),
    ]
    return Reaction(4.0, 7.2968; channels = channels, levels = levels)
end

function load_multi_pair_synthetic_reaction()
    p = Particle("p", 1, 1.00728 * AZURE2_AMU_MEV, "1/2+")
    c12 = Particle("12C", 6, 12.0 * AZURE2_AMU_MEV, "0+")
    o16 = Particle("16O", 8, 15.9949 * AZURE2_AMU_MEV, "0+")
    pair1 = ChannelPair(p, c12; separation_energy_mev = 1.94351, channel_radius_fm = 3.6)
    pair2 = ChannelPair(p, o16; separation_energy_mev = 4.0, channel_radius_fm = 4.5)
    channels = [
        ReactionChannel("a", pair1, 0, "1/2"),
        ReactionChannel("b", pair2, 0, "1/2"),
    ]
    level = Level("1/2+", 5.0, Dict("a" => Amplitude(0.177337), "b" => Amplitude(0.366527)))
    return Reaction(3.6, 1.94351; channels = channels, levels = [level])
end

function load_azr_fit_segments(fixture_dir::AbstractString)
    out_dir = joinpath(fixture_dir, "output")
    rx = r"^AZUREOut_aa=1_R=(\d+)\.out$"
    files = Tuple{Int, String}[]
    for fname in readdir(out_dir)
        m = match(rx, fname)
        m === nothing && continue
        push!(files, (parse(Int, m.captures[1]), joinpath(out_dir, fname)))
    end
    sort!(files; by = first)

    segments = Tuple{Dataset, Vector{Float64}}[]
    for (key, path) in files
        secs = _split_blank_sections(read(path, String))
        for (idx, sec) in enumerate(secs)
            mat = _read_azr_matrix(sec)
            ds = Dataset(
                mat[:, 1],
                mat[:, 3];
                values = mat[:, 6],
                sigma = mat[:, 7],
                unit = :barn,
                exit_pair = key,
                label = "R=$(key) segment $(idx)",
            )
            push!(segments, (ds, mat[:, 4]))
        end
    end
    return segments
end

function load_azr_best_fit(fixture_dir::AbstractString, start::Reaction)
    text = read(joinpath(fixture_dir, "output", "parameters.out"), String)
    blocks = [b for b in _split_blank_sections(text) if startswith(b, "J =")]
    length(blocks) == length(start.levels) || error("parameters.out block count mismatch")
    pairs = reaction_pairs(start)
    pair_keys = Dict(p => i for (i, p) in enumerate(pairs))
    lvl_re = r"E_level\s*=\s*([0-9.eE+-]+)\s*MeV"
    w_re = r"R =\s*(\d+)\s+l =\s*(\d+)\s+s =\s*([0-9.]+).*g_int =\s*(\S+)"

    new_levels = Level[]
    for (lvl, block) in zip(start.levels, blocks)
        hm = match(lvl_re, block)
        hm === nothing && error("malformed level header")
        by_ch = Dict{Tuple{Int, Int, Int}, Float64}()
        for m in eachmatch(w_re, block)
            ckey = (parse(Int, m.captures[1]), parse(Int, m.captures[2]), round(Int, 2.0 * parse(Float64, m.captures[3])))
            by_ch[ckey] = parse(Float64, m.captures[4])
        end
        widths = Dict{String, Width}()
        for lbl in keys(lvl.widths)
            ch = find_channel(start, lbl)
            ckey = (pair_keys[ch.pair], ch.ell, Resonax.twice_channel_spin(ch))
            widths[lbl] = Amplitude(by_ch[ckey])
        end
        push!(new_levels, Level(lvl.jpi, parse(Float64, hm.captures[1]), widths; fixed = lvl.fixed, kind = lvl.kind))
    end
    return Reaction(
        start.channel_radius_fm,
        start.separation_energy_mev;
        channels = start.channels,
        levels = new_levels,
        boundary_conditions = start.boundary_conditions,
        parameters = start.parameters,
        backgrounds = start.backgrounds,
    )
end

struct F18TableRow
    jpi::String
    ex_mev::Float64
    pair::String
    ell::Int
    s::Int
    gamma_kev::Float64
    amp::Float64
    channel_label::String
end

function f18_read_table_d1()
    rows = F18TableRow[]
    lines = [l for l in readlines(joinpath(_F18_FIXTURES_DIR, "thesis_table_d1.csv")) if !startswith(l, "#")]
    header = split(strip(lines[1]), ',')
    col = Dict(String(h) => i for (i, h) in enumerate(header))
    for l in lines[2:end]
        isempty(strip(l)) && continue
        f = split(strip(l), ',')
        p = String(f[col["pair"]])
        ell = parse(Int, f[col["ell"]])
        s = parse(Int, f[col["s"]])
        push!(
            rows,
            F18TableRow(
                String(f[col["jpi"]]),
                parse(Float64, f[col["ex_mev"]]),
                p,
                ell,
                s,
                parse(Float64, f[col["gamma_kev"]]),
                parse(Float64, f[col["amp"]]),
                "$(p) l=$(ell) s=$(s)",
            ),
        )
    end
    return rows
end

function f18_pairs()
    p_def = Dict(
        "a" => (2, "0+"),
        "14N" => (7, "1+"),
        "d" => (1, "1+"),
        "16O" => (8, "0+"),
        "p" => (1, "1/2+"),
        "17O" => (8, "5/2+"),
    )
    mk(lbl, key_m = lbl) = Particle(lbl, p_def[key_m][1], _F18_MASS_U[key_m] * AZURE2_AMU_MEV, p_def[key_m][2])
    members = Dict(
        "14N+a0" => (mk("a"), mk("14N")),
        "16O+d0" => (mk("d"), mk("16O")),
        "17O+p0" => (mk("p"), mk("17O")),
        "17O+p1" => (mk("p"), Particle("17O(1/2+)", 8, _F18_MASS_U["17O"] * AZURE2_AMU_MEV, "1/2+")),
    )
    return Dict(
        name => ChannelPair(
            proj, targ;
            channel_radius_fm = _F18_RADIUS_FM[name],
            separation_energy_mev = _F18_SEPARATION_MEV[name],
        )
            for (name, (proj, targ)) in members
    )
end

function f18_thesis_reaction()
    rows = f18_read_table_d1()
    by_name = f18_pairs()
    ch_keys = sort!(
        collect(Set((r.pair, r.ell, r.s) for r in rows));
        by = k -> (findfirst(==(k[1]), _F18_PAIRS)::Int, k[2], k[3]),
    )
    chs = ReactionChannel[
        ReactionChannel("$(k[1]) l=$(k[2]) s=$(k[3])", by_name[k[1]], k[2], string(k[3]))
            for k in ch_keys
    ]
    lvl_order = Tuple{String, Float64}[]
    grouped = Dict{Tuple{String, Float64}, Vector{F18TableRow}}()
    for r in rows
        key = (r.jpi, r.ex_mev)
        if !haskey(grouped, key)
            push!(lvl_order, key)
            grouped[key] = F18TableRow[]
        end
        push!(grouped[key], r)
    end
    lvls = Level[
        Level(
            jpi,
            ex,
            Dict{String, Width}(r.channel_label => Gamma(copysign(r.gamma_kev, r.amp)) for r in grouped[(jpi, ex)]),
        )
            for (jpi, ex) in lvl_order
    ]
    return Reaction(
        _F18_RADIUS_FM["14N+a0"],
        _F18_SEPARATION_MEV["14N+a0"];
        channels = chs,
        levels = lvls,
        parameters = :observed,
    )
end

function f18_load_datasets(; in_fit::Bool = true)
    rec = JSON.parsefile(joinpath(_F18_FIXTURES_DIR, "datasets.json"))
    out = Dataset[]
    for d in rec["datasets"]
        d["thesis_fit"] || continue
        ecm = Float64.(collect(d["ecm_mev"]))
        th = Float64.(collect(d["theta_cm_deg"]))
        vals = Float64.(collect(d["values_b_sr"]))
        sig = Float64.(collect(d["sigma_b_sr"]))
        ex = Float64.(collect(d["ex_mev"]))
        mask = if in_fit
            lo, hi = Float64(d["fit_window_ex_mev"][1]), Float64(d["fit_window_ex_mev"][2])
            Bool[(v >= lo - 1.0e-9) && (v <= hi + 1.0e-9) for v in ex]
        else
            trues(length(ecm))
        end
        sig_e_raw = d["energy_sigma_mev"]
        res = sig_e_raw === nothing ? nothing : Resolution(energy_sigma_mev = Float64.(collect(sig_e_raw))[mask])
        ep = findfirst(==(d["exit_pair"]), _F18_PAIRS)::Int
        push!(
            out,
            Dataset(
                ecm[mask],
                th[mask];
                values = vals[mask],
                sigma = sig[mask],
                unit = :barn,
                resolution = res,
                exit_pair = ep,
                label = String(d["label"]),
            ),
        )
    end
    return out
end

"""
    lab_to_cm_deg(theta_lab, m_a, m_A, m_b, m_B, e_in, e_out)

Centre-of-mass angle of ejectile `b` for `a + A -> b + B` (non-relativistic), with
entrance and exit centre-of-mass energies `e_in` and `e_out`. AZURE2 uses the same
kinematics: the fixtures agree to 2e-7 degrees.
"""
function lab_to_cm_deg(theta_lab, m_a, m_A, m_b, m_B, e_in, e_out)
    x = sqrt(m_a * m_b * e_in / (m_A * m_B * e_out))
    t = deg2rad(theta_lab)
    return rad2deg(t + asin(x * sin(t)))
end

"""
Relative tolerance for a Resonax prediction against full-precision AZURE2 output at
rows where GSL Coulomb functions are accurate. The measured agreement is 3e-6 at most
and 2e-7 at the median. The remainder comes from physical constants and the 8-digit
amplitudes of the 12C loader.
"""
const AZURE2_EXACT_RTOL = 1.0e-5

"""
    azure2_row_tolerances(fixture_dir, file) -> Vector{Vector{Float64}}

Per-row relative tolerances for one AZUREOut file: `max(AZURE2_EXACT_RTOL, d)`, where
`d` is the GSL Coulomb error of that row from `gsl_coulomb_check.json`. Where GSL is
inaccurate, AZURE2 itself is off by about `d`, so the gate cannot be tighter.
"""
function azure2_row_tolerances(fixture_dir::AbstractString, file::AbstractString)
    check = JSON.parsefile(joinpath(fixture_dir, "gsl_coulomb_check.json"))
    return [Float64[max(AZURE2_EXACT_RTOL, d) for d in sec] for sec in check["deviation_by_file"][file]]
end
