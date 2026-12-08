# User-facing R-matrix reaction types: particles, channel pairs, channels,
# levels, smooth backgrounds, and reactions.

"""
    Particle(label, z, mass_mev, jpi="0+")

A particle with label, charge number `z`, mass in MeV, and spin-parity `jpi`.
"""
struct Particle
    label::String
    z::Int
    mass_mev::Float64
    jpi::String

    function Particle(label::AbstractString, z::Integer, mass_mev::Real, jpi::AbstractString = "0+")
        parse_jpi(jpi)
        lbl = String(label)
        if isempty(strip(lbl))
            throw(ArgumentError("label must not be empty"))
        end
        if z isa Bool
            throw(TypeError(:Particle, "z", Integer, z))
        end
        z_int = Int(z)
        if z_int < 0
            throw(ArgumentError("z must be non-negative"))
        end
        m = Float64(mass_mev)
        if !isfinite(m) || m <= 0.0
            throw(ArgumentError("mass_mev must be finite and positive"))
        end
        return new(lbl, z_int, m, String(jpi))
    end
end

Particle(label::AbstractString; z::Integer, mass_mev::Real, jpi::AbstractString = "0+") =
    Particle(label, z, mass_mev, jpi)

twice_spin(p::Particle) = parse_jpi(p.jpi).twice_j
parity(p::Particle) = parse_jpi(p.jpi).parity

function to_spec(p::Particle)
    jpi = parse_jpi(p.jpi)
    return ParticleSpec(p.label, p.z, p.mass_mev, jpi.twice_j, jpi.parity)
end

"""
    ChannelPair(projectile, target; threshold_mev=0.0, channel_radius_fm=nothing, separation_energy_mev=nothing)

Ordered projectile-target particle pair.
"""
struct ChannelPair
    projectile::Particle
    target::Particle
    threshold_mev::Float64
    channel_radius_fm::Union{Nothing, Float64}
    separation_energy_mev::Union{Nothing, Float64}

    function ChannelPair(
            projectile::Particle,
            target::Particle;
            threshold_mev::Real = 0.0,
            channel_radius_fm::Union{Nothing, Real} = nothing,
            separation_energy_mev::Union{Nothing, Real} = nothing,
        )
        thr = Float64(threshold_mev)
        rad = channel_radius_fm === nothing ? nothing : Float64(channel_radius_fm)
        sep = separation_energy_mev === nothing ? nothing : Float64(separation_energy_mev)
        if rad !== nothing && (!isfinite(rad) || rad <= 0.0)
            throw(ArgumentError("channel_radius_fm must be positive and finite"))
        end
        if sep !== nothing && !isfinite(sep)
            throw(ArgumentError("separation_energy_mev must be finite"))
        end
        return new(projectile, target, thr, rad, sep)
    end
end

ChannelPair(
    projectile::Particle,
    target::Particle,
    threshold_mev::Real,
    channel_radius_fm::Union{Nothing, Real} = nothing,
    separation_energy_mev::Union{Nothing, Real} = nothing,
) = ChannelPair(
    projectile,
    target;
    threshold_mev = threshold_mev,
    channel_radius_fm = channel_radius_fm,
    separation_energy_mev = separation_energy_mev,
)

to_spec(pair::ChannelPair) =
    ParticlePairSpec(to_spec(pair.projectile), to_spec(pair.target), pair.threshold_mev)

reduced_mass_mev(pair::ChannelPair) = reduced_mass_mev_c2(to_spec(pair))

"""
    ReactionChannel(label, pair, ell, channel_spin)

Particle pair coupled to orbital angular momentum `ell` and channel spin `s`.
"""
struct ReactionChannel
    label::String
    pair::ChannelPair
    ell::Int
    channel_spin::String

    function ReactionChannel(label::AbstractString, pair::ChannelPair, ell::Integer, channel_spin::AbstractString)
        lbl = String(label)
        if isempty(strip(lbl))
            throw(ArgumentError("label must not be a blank string"))
        end
        l = _validate_ell(ell)
        _parse_twice(channel_spin, "channel_spin")
        return new(lbl, pair, l, String(channel_spin))
    end
end

ReactionChannel(label::AbstractString, pair::ChannelPair; ell::Integer, channel_spin::AbstractString) =
    ReactionChannel(label, pair, ell, channel_spin)

twice_channel_spin(ch::ReactionChannel) = _parse_twice(ch.channel_spin, "channel_spin")

"""
    Gamma(value_kev)

Partial width in keV, signed by the reduced-width amplitude.
"""
struct Gamma
    value_kev::Float64
    Gamma(value_kev::Real) = new(Float64(value_kev))
end

"""
    Amplitude(value_mev_sqrt)

Reduced-width amplitude in MeV^(1/2).
"""
struct Amplitude
    value_mev_sqrt::Float64
    Amplitude(value_mev_sqrt::Real) = new(Float64(value_mev_sqrt))
end

"""Partial width represented as a `Gamma` (keV) or an `Amplitude` (MeV^(1/2))."""
const Width = Union{Gamma, Amplitude}

const _PARAMETER_FORMS = (:formal, :observed)
const _LEVEL_KINDS = (:resonance, :known)
const _BACKGROUND_ORDERS = (:constant, :linear)

"""
    Level(jpi, energy_mev, widths; fixed=false, kind=:resonance, energy_range=nothing, width_max=nothing)

One R-matrix level with spin-parity `jpi`, energy in MeV, and a channel-width map.
"""
struct Level
    jpi::String
    energy_mev::Float64
    widths::Dict{String, Width}
    fixed::Union{Bool, Set{String}}
    kind::Symbol
    energy_range::Union{Nothing, Tuple{Float64, Float64}}
    width_max::Union{Nothing, Dict{String, Width}}

    function Level(
            jpi::AbstractString,
            energy_mev::Real,
            widths::AbstractDict;
            fixed::Union{Bool, AbstractVector, AbstractSet} = false,
            kind::Union{Symbol, AbstractString} = :resonance,
            energy_range::Union{Nothing, Tuple{Real, Real}} = nothing,
            width_max::Union{Nothing, AbstractDict} = nothing,
        )
        parse_jpi(jpi)
        e_mev = Float64(energy_mev)
        if isempty(widths)
            throw(ArgumentError("widths must be a non-empty map of channel label to Width"))
        end
        w_dict = Dict{String, Width}()
        for (k, v) in widths
            if !(v isa Width)
                throw(TypeError(:Level, "width", Width, v))
            end
            w_dict[String(k)] = v
        end

        fixed_norm = if fixed isa Bool
            fixed
        else
            names = Set{String}(String.(collect(fixed)))
            allowed = Set{String}(["energy"; collect(keys(w_dict))])
            unknown = setdiff(names, allowed)
            if !isempty(unknown)
                throw(
                    ArgumentError(
                        "fixed names parameters the level does not have: $(sort!(collect(unknown)))"
                    )
                )
            end
            names
        end

        kind_sym = kind isa Symbol ? kind : Symbol(kind)
        if !(kind_sym in _LEVEL_KINDS)
            throw(ArgumentError("kind must be one of $(_LEVEL_KINDS)"))
        end

        e_range = if energy_range === nothing
            nothing
        else
            lo, hi = Float64(energy_range[1]), Float64(energy_range[2])
            if !(lo <= e_mev <= hi)
                throw(ArgumentError("energy_mev=$(e_mev) is outside energy_range=($(lo), $(hi))"))
            end
            (lo, hi)
        end

        w_max_dict = if width_max === nothing
            nothing
        else
            extra = setdiff(Set{String}(String.(collect(keys(width_max)))), Set{String}(keys(w_dict)))
            if !isempty(extra)
                throw(
                    ArgumentError(
                        "width_max names channels the level has no width in: $(sort!(collect(extra)))"
                    )
                )
            end
            Dict{String, Width}(String(k) => v for (k, v) in width_max)
        end

        return new(String(jpi), e_mev, w_dict, fixed_norm, kind_sym, e_range, w_max_dict)
    end
end

Base.:(==)(a::Level, b::Level) =
    a.jpi == b.jpi &&
    a.energy_mev == b.energy_mev &&
    a.widths == b.widths &&
    a.fixed == b.fixed &&
    a.kind == b.kind &&
    a.energy_range == b.energy_range &&
    a.width_max == b.width_max

Base.hash(l::Level, h::UInt) =
    hash((l.jpi, l.energy_mev, l.widths, l.fixed, l.kind, l.energy_range, l.width_max), h)

spin_parity(lvl::Level) = parse_jpi(lvl.jpi)

"""Return `true` when a fit keeps `parameter` (`"energy"` or a channel label) fixed."""
function is_fixed(lvl::Level, parameter::AbstractString)
    if lvl.fixed isa Bool
        return lvl.fixed
    end
    return String(parameter) in lvl.fixed
end

"""
    Background(jpi, channels, r0; r1=nothing, reference_energy_mev=0.0, fixed=false, r0_max=nothing, r1_max=nothing, min_width_mev=nothing)

Smooth R-matrix background `R_bg(E) = R_0 + (E - E_0) R_1` for one `J^pi` sector.
"""
struct Background
    jpi::String
    channels::Vector{String}
    r0::Matrix{Float64}
    r1::Union{Nothing, Vector{Float64}}
    reference_energy_mev::Float64
    fixed::Bool
    r0_max::Union{Nothing, Matrix{Float64}}
    r1_max::Union{Nothing, Vector{Float64}}
    min_width_mev::Union{Nothing, Float64}

    function Background(
            jpi::AbstractString,
            channels::AbstractVector{<:AbstractString},
            r0::AbstractMatrix{<:Real};
            r1::Union{Nothing, AbstractVector{<:Real}} = nothing,
            reference_energy_mev::Real = 0.0,
            fixed::Bool = false,
            r0_max::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
            r1_max::Union{Nothing, AbstractVector{<:Real}} = nothing,
            min_width_mev::Union{Nothing, Real} = nothing,
        )
        parse_jpi(jpi)
        ch = String.(collect(channels))
        if isempty(ch) || any(c -> isempty(strip(c)), ch)
            throw(ArgumentError("channels must be a non-empty sequence of channel labels"))
        end
        if length(unique(ch)) != length(ch)
            throw(ArgumentError("background channel labels must be unique"))
        end
        n = length(ch)

        r0_arr = Float64.(collect(r0))
        if size(r0_arr) != (n, n)
            throw(ArgumentError("r0 must have shape ($(n), $(n)), got $(size(r0_arr))"))
        end
        if !all(isfinite, r0_arr)
            throw(ArgumentError("r0 must be finite"))
        end
        if !isapprox(r0_arr, transpose(r0_arr); rtol = 0.0, atol = 1.0e-12)
            throw(ArgumentError("r0 must be symmetric"))
        end
        r0_sym = 0.5 .* (r0_arr .+ transpose(r0_arr))

        r1_vec = if r1 === nothing
            nothing
        else
            arr = Float64.(collect(r1))
            if length(arr) != n
                throw(ArgumentError("r1 must have length $(n), got $(length(arr))"))
            end
            if !all(isfinite, arr)
                throw(ArgumentError("r1 must be finite"))
            end
            if any(x -> x < 0.0, arr)
                throw(ArgumentError("r1 must be non-negative"))
            end
            arr
        end

        ref = Float64(reference_energy_mev)
        if !isfinite(ref)
            throw(ArgumentError("reference_energy_mev must be finite"))
        end

        r0_max_arr = if r0_max === nothing
            nothing
        else
            m0 = Float64.(collect(r0_max))
            if size(m0) != (n, n)
                throw(ArgumentError("r0_max must have shape ($(n), $(n)), got $(size(m0))"))
            end
            if any(isnan, m0) || any(x -> x < 0.0, m0)
                throw(ArgumentError("r0_max must be non-negative"))
            end
            finite = isfinite.(m0) .& isfinite.(transpose(m0))
            if (isinf.(m0) != isinf.(transpose(m0))) || !isapprox(
                    ifelse.(finite, m0, 0.0),
                    ifelse.(finite, transpose(m0), 0.0);
                    rtol = 0.0,
                    atol = 1.0e-12,
                )
                throw(ArgumentError("r0_max must be symmetric"))
            end
            ifelse.(finite, 0.5 .* (m0 .+ transpose(m0)), m0)
        end

        r1_max_arr = if r1_max === nothing
            nothing
        else
            if r1_vec === nothing
                throw(ArgumentError("r1_max requires r1 (order=:linear)"))
            end
            m1 = Float64.(collect(r1_max))
            if length(m1) != n
                throw(ArgumentError("r1_max must have length $(n), got $(length(m1))"))
            end
            if any(isnan, m1) || any(x -> x < 0.0, m1)
                throw(ArgumentError("r1_max must be non-negative"))
            end
            m1
        end

        mw = if min_width_mev === nothing
            nothing
        else
            v = Float64(min_width_mev)
            if !isfinite(v) || v <= 0.0
                throw(ArgumentError("min_width_mev must be positive and finite"))
            end
            v
        end

        return new(String(jpi), ch, r0_sym, r1_vec, ref, fixed, r0_max_arr, r1_max_arr, mw)
    end
end

function Background(
        jpi::AbstractString,
        channels::AbstractVector{<:AbstractString},
        r0::AbstractVector{<:AbstractVector{<:Real}};
        kwargs...,
    )
    n = length(channels)
    mat = Matrix{Float64}(undef, n, length(r0) == n ? length(r0[1]) : 0)
    if length(r0) != n
        throw(ArgumentError("r0 must have $(n) rows, got $(length(r0))"))
    end
    for i in 1:n
        if length(r0[i]) != n
            throw(ArgumentError("r0 row $(i) must have length $(n), got $(length(r0[i]))"))
        end
        for j in 1:n
            mat[i, j] = Float64(r0[i][j])
        end
    end
    return Background(jpi, channels, mat; kwargs...)
end

Base.:(==)(a::Background, b::Background) =
    a.jpi == b.jpi &&
    a.channels == b.channels &&
    a.r0 == b.r0 &&
    a.r1 == b.r1 &&
    a.reference_energy_mev == b.reference_energy_mev &&
    a.fixed == b.fixed &&
    a.r0_max == b.r0_max &&
    a.r1_max == b.r1_max &&
    a.min_width_mev == b.min_width_mev

Base.hash(b::Background, h::UInt) = hash(
    (
        b.jpi,
        b.channels,
        b.r0,
        b.r1,
        b.reference_energy_mev,
        b.fixed,
        b.r0_max,
        b.r1_max,
        b.min_width_mev,
    ), h
)

spin_parity(bg::Background) = parse_jpi(bg.jpi)
background_order(bg::Background) = bg.r1 === nothing ? :constant : :linear

"""
    zero_background(jpi, channels; order=:constant, reference_energy_mev=0.0, fixed=false, min_width_mev=nothing)

Create a zero-initialized smooth `Background` for one `J^pi` sector.
"""
function zero_background(
        jpi::AbstractString,
        channels::AbstractVector{<:AbstractString};
        order::Union{Symbol, AbstractString} = :constant,
        reference_energy_mev::Real = 0.0,
        fixed::Bool = false,
        min_width_mev::Union{Nothing, Real} = nothing,
    )
    ord = order isa Symbol ? order : Symbol(order)
    if !(ord in _BACKGROUND_ORDERS)
        throw(ArgumentError("order must be one of $(_BACKGROUND_ORDERS), got $(repr(order))"))
    end
    n = length(channels)
    r0 = zeros(Float64, n, n)
    r1 = ord === :linear ? zeros(Float64, n) : nothing
    return Background(
        jpi,
        channels,
        r0;
        r1 = r1,
        reference_energy_mev = reference_energy_mev,
        fixed = fixed,
        min_width_mev = min_width_mev,
    )
end

"""
    Sector

Levels, channels, and optional smooth background for one `J^pi` sector.
"""
struct Sector
    jpi::SpinParity
    channels::Vector{ReactionChannel}
    levels::Vector{Level}
    background::Union{Nothing, Background}
end

"""Boundary conditions keyed by `(J^pi, channel_label)`."""
const BoundaryConditions = Dict{Tuple{String, String}, Float64}

"""
    Reaction(channel_radius_fm, separation_energy_mev; channels, levels=Level[], boundary_conditions=nothing, parameters=:formal, backgrounds=Background[])

Complete R-matrix reaction specification.
"""
struct Reaction
    channel_radius_fm::Float64
    separation_energy_mev::Float64
    channels::Vector{ReactionChannel}
    levels::Vector{Level}
    boundary_conditions::Union{Nothing, BoundaryConditions}
    parameters::Symbol
    backgrounds::Vector{Background}

    function Reaction(
            channel_radius_fm::Real,
            separation_energy_mev::Real;
            channels::AbstractVector{ReactionChannel},
            levels::AbstractVector{Level} = Level[],
            boundary_conditions::Union{Nothing, AbstractDict} = nothing,
            parameters::Union{Symbol, AbstractString} = :formal,
            backgrounds::AbstractVector{Background} = Background[],
        )
        pform = parameters isa Symbol ? parameters : Symbol(parameters)
        if !(pform in _PARAMETER_FORMS)
            throw(ArgumentError("parameters must be one of $(_PARAMETER_FORMS), got $(repr(parameters))"))
        end
        rad = Float64(channel_radius_fm)
        sep = Float64(separation_energy_mev)
        if !isfinite(rad) || rad <= 0.0
            throw(ArgumentError("channel_radius_fm must be positive"))
        end
        if !isfinite(sep)
            throw(ArgumentError("separation_energy_mev must be finite"))
        end
        ch_vec = collect(channels)
        if isempty(ch_vec)
            throw(ArgumentError("channels must not be empty"))
        end
        labels = [c.label for c in ch_vec]
        if length(unique(labels)) != length(labels)
            throw(ArgumentError("channel labels must be unique"))
        end
        label_set = Set(labels)
        lvl_vec = collect(levels)
        for lvl in lvl_vec
            for lbl in keys(lvl.widths)
                if !(lbl in label_set)
                    throw(
                        ArgumentError(
                            "level at $(lvl.energy_mev) MeV references unknown channel $(repr(lbl))"
                        )
                    )
                end
            end
        end
        bg_vec = collect(backgrounds)
        seen_bg = Set{SpinParity}()
        for bg in bg_vec
            jpi = spin_parity(bg)
            if jpi in seen_bg
                throw(ArgumentError("duplicate background for Jpi $(format_jpi(jpi))"))
            end
            push!(seen_bg, jpi)
            for lbl in bg.channels
                if !(lbl in label_set)
                    throw(
                        ArgumentError(
                            "background for $(bg.jpi) references unknown channel $(repr(lbl))"
                        )
                    )
                end
            end
        end
        bcs = if boundary_conditions === nothing
            nothing
        else
            out = BoundaryConditions()
            for ((jpi, lbl), val) in boundary_conditions
                lbl_s = String(lbl)
                if !(lbl_s in label_set)
                    throw(ArgumentError("boundary_conditions names unknown channel $(repr(lbl_s))"))
                end
                out[(format_jpi(parse_jpi(String(jpi))), lbl_s)] = Float64(val)
            end
            out
        end
        return new(rad, sep, ch_vec, lvl_vec, bcs, pform, bg_vec)
    end
end

function Reaction(
        channel_radius_fm::Real,
        separation_energy_mev::Real,
        channels::AbstractVector{ReactionChannel},
        levels::AbstractVector{Level} = Level[];
        boundary_conditions::Union{Nothing, AbstractDict} = nothing,
        parameters::Union{Symbol, AbstractString} = :formal,
        backgrounds::AbstractVector{Background} = Background[],
    )
    return Reaction(
        channel_radius_fm,
        separation_energy_mev;
        channels = channels,
        levels = levels,
        boundary_conditions = boundary_conditions,
        parameters = parameters,
        backgrounds = backgrounds,
    )
end

Base.:(==)(a::Reaction, b::Reaction) =
    a.channel_radius_fm == b.channel_radius_fm &&
    a.separation_energy_mev == b.separation_energy_mev &&
    a.channels == b.channels &&
    a.levels == b.levels &&
    a.boundary_conditions == b.boundary_conditions &&
    a.parameters == b.parameters &&
    a.backgrounds == b.backgrounds

"""Return the entrance particle pair of `rxn`."""
entrance_pair(rxn::Reaction) = rxn.channels[1].pair

"""Return the distinct particle pairs of `rxn`, with the entrance pair first."""
function reaction_pairs(rxn::Reaction)
    ordered = ChannelPair[entrance_pair(rxn)]
    for ch in rxn.channels
        if !(ch.pair in ordered)
            push!(ordered, ch.pair)
        end
    end
    return ordered
end

"""Find the channel with label `lbl` in `rxn`."""
function find_channel(rxn::Reaction, lbl::AbstractString)
    for ch in rxn.channels
        if ch.label == lbl
            return ch
        end
    end
    throw(KeyError(lbl))
end

"""Return the pair channel radius in fm if set, or the reaction radius."""
effective_channel_radius(pair::ChannelPair, rxn::Reaction) =
    pair.channel_radius_fm === nothing ? rxn.channel_radius_fm : pair.channel_radius_fm

"""Return the pair separation energy in MeV if set, or the reaction separation energy."""
effective_separation_energy(pair::ChannelPair, rxn::Reaction) =
    pair.separation_energy_mev === nothing ? rxn.separation_energy_mev : pair.separation_energy_mev

"""Wigner limit of the reduced-width amplitude for channel `lbl` in MeV^(1/2)."""
function wigner_limit(rxn::Reaction, lbl::AbstractString)
    ch = find_channel(rxn, lbl)
    radius = effective_channel_radius(ch.pair, rxn)
    return sqrt(3.0 * HBAR_C_MEV_FM^2 / (2.0 * reduced_mass_mev(ch.pair) * radius^2))
end

"""Group levels and smooth backgrounds of `rxn` by `J^pi`, sorted by `(2J, parity)`."""
function reaction_sectors(rxn::Reaction)
    channel_by_label = Dict(c.label => c for c in rxn.channels)
    groups = Dict{SpinParity, Vector{Level}}()
    for lvl in rxn.levels
        push!(get!(groups, spin_parity(lvl), Level[]), lvl)
    end
    bg_by_jpi = Dict(spin_parity(bg) => bg for bg in rxn.backgrounds)
    all_jpis = union(Set(keys(groups)), Set(keys(bg_by_jpi)))

    sectors = Sector[]
    for jpi in all_jpis
        lvls = get(groups, jpi, Level[])
        bg = get(bg_by_jpi, jpi, nothing)
        used = Set{String}()
        for lvl in lvls
            union!(used, keys(lvl.widths))
        end
        if bg !== nothing
            union!(used, bg.channels)
        end
        sector_channels = [channel_by_label[c.label] for c in rxn.channels if c.label in used]
        for ch in sector_channels
            ps = to_spec(ch.pair)
            if !is_allowed_channel(
                    ps.projectile.twice_spin,
                    ps.target.twice_spin,
                    ps.projectile.parity,
                    ps.target.parity,
                    twice_channel_spin(ch),
                    ch.ell,
                    jpi,
                )
                throw(
                    ArgumentError(
                        "channel $(repr(ch.label)) (ell=$(ch.ell), s=$(ch.channel_spin)) is not allowed for Jpi sector $(format_jpi(jpi))"
                    )
                )
            end
        end
        push!(sectors, Sector(jpi, sector_channels, lvls, bg))
    end
    sort!(sectors; by = s -> (s.jpi.twice_j, Int(s.jpi.parity)))
    return sectors
end

function _allowed_channels(channels::Vector{ReactionChannel})
    found = Dict{SpinParity, Vector{ReactionChannel}}()
    for ch in channels
        ps = to_spec(ch.pair)
        par = channel_parity(ps.projectile.parity, ps.target.parity, ch.ell)
        for tj in coupled_twice_j(twice_channel_spin(ch), 2 * ch.ell)
            push!(get!(found, SpinParity(tj, par), ReactionChannel[]), ch)
        end
    end
    ordered_keys = sort!(collect(keys(found)); by = jpi -> (jpi.twice_j, Int(jpi.parity)))
    return [(jpi, found[jpi]) for jpi in ordered_keys]
end

function _data_window(datasets::AbstractVector{Dataset})
    if isempty(datasets)
        throw(ArgumentError("datasets must be a non-empty sequence of non-empty datasets"))
    end
    lo = minimum(minimum(d.energies_mev) for d in datasets)
    hi = maximum(maximum(d.energies_mev) for d in datasets)
    return Float64(lo), Float64(hi)
end

"""
    with_background(rxn::Reaction, datasets; order=:constant, jpis=nothing, pairs=:measured) -> Reaction

Return `rxn` with a zero-initialized smooth background in each active `J^pi` sector.
"""
function with_background(
        rxn::Reaction,
        datasets::AbstractVector{Dataset};
        order::Union{Symbol, AbstractString} = :constant,
        jpis::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
        pairs = :measured,
    )
    ord = order isa Symbol ? order : Symbol(order)
    if !(ord in _BACKGROUND_ORDERS)
        throw(ArgumentError("order must be one of $(_BACKGROUND_ORDERS), got $(repr(order))"))
    end
    pair_list = reaction_pairs(rxn)
    pair_index = Dict(p => idx for (idx, p) in enumerate(pair_list))
    n_pairs = length(pair_list)

    allowed_pairs = if pairs === :all || pairs == "all"
        Set(1:n_pairs)
    elseif pairs === :measured || pairs == "measured"
        for d in datasets
            if !(1 <= d.exit_pair <= n_pairs)
                throw(
                    ArgumentError(
                        "dataset $(repr(d.label)) has exit_pair=$(d.exit_pair); reaction has $(n_pairs) pairs"
                    )
                )
            end
        end
        union(Set([1]), Set(d.exit_pair for d in datasets))
    elseif pairs isa AbstractVector || pairs isa Tuple || pairs isa AbstractSet
        s = Set{Int}()
        for p in pairs
            p isa Bool && throw(ArgumentError("pair index must be an integer, got $(repr(p))"))
            pi = Int(p)
            if !(1 <= pi <= n_pairs)
                throw(ArgumentError("pair index $(pi) out of range for $(n_pairs) pairs"))
            end
            push!(s, pi)
        end
        s
    else
        throw(ArgumentError("pairs must be :all, :measured, or a sequence of 1-based pair indices"))
    end

    lo, hi = _data_window(datasets)
    reference = 0.5 * (lo + hi) + rxn.separation_energy_mev
    existing_sectors = Dict(s.jpi => s for s in reaction_sectors(rxn))
    existing_bg = Set(spin_parity(bg) for bg in rxn.backgrounds)
    allowed = _allowed_channels(rxn.channels)
    allowed_dict = Dict(jpi => chs for (jpi, chs) in allowed)

    wanted = if jpis === nothing
        [jpi for (jpi, chs) in allowed if any(pair_index[c.pair] == 1 for c in chs)]
    else
        [parse_jpi(j) for j in jpis]
    end

    added = Background[]
    for jpi in wanted
        jpi in existing_bg && continue
        sec = get(existing_sectors, jpi, nothing)
        base_chs = sec !== nothing ? sec.channels : get(allowed_dict, jpi, nothing)
        if base_chs === nothing || isempty(base_chs)
            throw(ArgumentError("no declared channel allows Jpi $(format_jpi(jpi))"))
        end
        chs = [c for c in base_chs if pair_index[c.pair] in allowed_pairs]
        if isempty(chs)
            jpis === nothing && continue
            throw(ArgumentError("no channel of Jpi $(format_jpi(jpi)) belongs to the selected pairs"))
        end
        push!(
            added,
            zero_background(
                format_jpi(jpi),
                [c.label for c in chs];
                order = ord,
                reference_energy_mev = reference,
            ),
        )
    end
    return Reaction(
        rxn.channel_radius_fm,
        rxn.separation_energy_mev;
        channels = rxn.channels,
        levels = rxn.levels,
        boundary_conditions = rxn.boundary_conditions,
        parameters = rxn.parameters,
        backgrounds = [rxn.backgrounds; added],
    )
end

function _default_background_bounds(
        rxn::Reaction,
        lo::Float64,
        hi::Float64;
        min_width_mev::Union{Nothing, Float64},
        cap::Float64,
    )
    span = hi - lo
    sep0 = effective_separation_energy(reaction_pairs(rxn)[1], rxn)
    data_lo_ex = lo + sep0
    data_hi_ex = hi + sep0
    default_mw = min_width_mev === nothing ? max(0.5 * span, 0.5) : Float64(min_width_mev)

    out = Background[]
    for bg in rxn.backgrounds
        n_c = length(bg.channels)
        mw = bg.min_width_mev === nothing ? default_mw : bg.min_width_mev
        r0_max = bg.r0_max === nothing ? fill(Float64(cap), n_c, n_c) : bg.r0_max
        r1_max = bg.r1_max
        if bg.r1 !== nothing && r1_max === nothing
            delta_e = max(
                abs(data_lo_ex - bg.reference_energy_mev),
                abs(data_hi_ex - bg.reference_energy_mev),
                0.5 * span,
                0.1,
            )
            r1_max = fill(Float64(cap / delta_e), n_c)
        end
        push!(
            out,
            Background(
                bg.jpi,
                bg.channels,
                bg.r0;
                r1 = bg.r1,
                reference_energy_mev = bg.reference_energy_mev,
                fixed = bg.fixed,
                r0_max = r0_max,
                r1_max = r1_max,
                min_width_mev = mw,
            ),
        )
    end
    return out
end

"""
    with_default_constraints(rxn::Reaction, datasets; margin=0.2, resonance_wigner=3.0, background_min_width_mev=nothing, background_cap=20.0) -> Reaction

Return `rxn` with default energy bounds, width bounds, and background smoothness widths.
"""
function with_default_constraints(
        rxn::Reaction,
        datasets::AbstractVector{Dataset};
        margin::Real = 0.2,
        resonance_wigner::Real = 3.0,
        background_min_width_mev::Union{Nothing, Real} = nothing,
        background_cap::Real = 20.0,
    )
    mw_arg = background_min_width_mev === nothing ? nothing : Float64(background_min_width_mev)
    if mw_arg !== nothing && (!isfinite(mw_arg) || mw_arg <= 0.0)
        throw(ArgumentError("background_min_width_mev must be positive and finite"))
    end
    cap = Float64(background_cap)
    if !isfinite(cap) || cap <= 0.0
        throw(ArgumentError("background_cap must be positive and finite"))
    end

    lo, hi = _data_window(datasets)
    span = hi - lo
    m = Float64(margin)
    e_lo = lo - m * span + rxn.separation_energy_mev
    e_hi = hi + m * span + rxn.separation_energy_mev
    rw = Float64(resonance_wigner)

    levels = Level[]
    for lvl in rxn.levels
        er = lvl.energy_range
        if er === nothing && lvl.kind === :resonance && e_lo <= lvl.energy_mev <= e_hi
            er = (e_lo, e_hi)
        end
        wm = lvl.width_max
        if wm === nothing
            wm = Dict{String, Width}(
                lbl => Amplitude(rw * wigner_limit(rxn, lbl)) for lbl in keys(lvl.widths)
            )
        end
        push!(
            levels,
            Level(
                lvl.jpi,
                lvl.energy_mev,
                lvl.widths;
                fixed = lvl.fixed,
                kind = lvl.kind,
                energy_range = er,
                width_max = wm,
            ),
        )
    end

    bgs = isempty(rxn.backgrounds) ? Background[] :
        _default_background_bounds(rxn, lo, hi; min_width_mev = mw_arg, cap = cap)

    return Reaction(
        rxn.channel_radius_fm,
        rxn.separation_energy_mev;
        channels = rxn.channels,
        levels = levels,
        boundary_conditions = rxn.boundary_conditions,
        parameters = rxn.parameters,
        backgrounds = bgs,
    )
end

function _width_to_dict(w::Width)
    if w isa Gamma
        return Dict{String, Any}("kind" => "Gamma", "value_kev" => w.value_kev)
    end
    return Dict{String, Any}("kind" => "Amplitude", "value_mev_sqrt" => w.value_mev_sqrt)
end

function _width_from_dict(d::AbstractDict)
    k = d["kind"]
    k == "Gamma" && return Gamma(d["value_kev"])
    k == "Amplitude" && return Amplitude(d["value_mev_sqrt"])
    throw(ArgumentError("unknown width kind $(repr(k))"))
end

function to_dict(p::Particle)
    return Dict{String, Any}(
        "label" => p.label, "z" => p.z, "mass_mev" => p.mass_mev, "jpi" => p.jpi
    )
end

function _particle_from_dict(d::AbstractDict)
    return Particle(d["label"], d["z"], d["mass_mev"], d["jpi"])
end

function to_dict(pair::ChannelPair)
    return Dict{String, Any}(
        "projectile" => to_dict(pair.projectile),
        "target" => to_dict(pair.target),
        "threshold_mev" => pair.threshold_mev,
        "channel_radius_fm" => pair.channel_radius_fm,
        "separation_energy_mev" => pair.separation_energy_mev,
    )
end

function _pair_from_dict(d::AbstractDict)
    return ChannelPair(
        _particle_from_dict(d["projectile"]),
        _particle_from_dict(d["target"]);
        threshold_mev = d["threshold_mev"],
        channel_radius_fm = get(d, "channel_radius_fm", nothing),
        separation_energy_mev = get(d, "separation_energy_mev", nothing),
    )
end

function to_dict(lvl::Level)
    return Dict{String, Any}(
        "jpi" => lvl.jpi,
        "energy_mev" => lvl.energy_mev,
        "widths" => Dict(k => _width_to_dict(v) for (k, v) in lvl.widths),
        "fixed" => lvl.fixed isa Bool ? lvl.fixed : sort!(collect(lvl.fixed)),
        "kind" => String(lvl.kind),
        "energy_range" => lvl.energy_range === nothing ? nothing : [lvl.energy_range[1], lvl.energy_range[2]],
        "width_max" => lvl.width_max === nothing ? nothing : Dict(k => _width_to_dict(v) for (k, v) in lvl.width_max),
    )
end

function _level_from_dict(d::AbstractDict)
    er_raw = get(d, "energy_range", nothing)
    er = er_raw === nothing ? nothing : (Float64(er_raw[1]), Float64(er_raw[2]))
    wm_raw = get(d, "width_max", nothing)
    wm = wm_raw === nothing ? nothing : Dict{String, Width}(k => _width_from_dict(v) for (k, v) in wm_raw)
    f_raw = d["fixed"]
    fixed_val = f_raw isa Bool ? f_raw : String.(collect(f_raw))
    return Level(
        d["jpi"],
        d["energy_mev"],
        Dict{String, Width}(k => _width_from_dict(v) for (k, v) in d["widths"]);
        fixed = fixed_val,
        kind = Symbol(d["kind"]),
        energy_range = er,
        width_max = wm,
    )
end

function _mat_to_rows(m::Matrix{Float64})
    return [collect(m[i, :]) for i in 1:size(m, 1)]
end

function _rows_to_mat(rows)
    n = length(rows)
    mat = Matrix{Float64}(undef, n, n)
    for i in 1:n, j in 1:n
        mat[i, j] = Float64(rows[i][j])
    end
    return mat
end

function to_dict(bg::Background)
    return Dict{String, Any}(
        "jpi" => bg.jpi,
        "channels" => copy(bg.channels),
        "r0" => _mat_to_rows(bg.r0),
        "r1" => bg.r1 === nothing ? nothing : copy(bg.r1),
        "reference_energy_mev" => bg.reference_energy_mev,
        "fixed" => bg.fixed,
        "r0_max" => bg.r0_max === nothing ? nothing : _mat_to_rows(bg.r0_max),
        "r1_max" => bg.r1_max === nothing ? nothing : copy(bg.r1_max),
        "min_width_mev" => bg.min_width_mev,
    )
end

function _background_from_dict(d::AbstractDict)
    r1_raw = get(d, "r1", nothing)
    r0m_raw = get(d, "r0_max", nothing)
    r1m_raw = get(d, "r1_max", nothing)
    mw_raw = get(d, "min_width_mev", nothing)
    return Background(
        d["jpi"],
        String.(collect(d["channels"])),
        _rows_to_mat(d["r0"]);
        r1 = r1_raw === nothing ? nothing : Float64.(collect(r1_raw)),
        reference_energy_mev = Float64(get(d, "reference_energy_mev", 0.0)),
        fixed = Bool(get(d, "fixed", false)),
        r0_max = r0m_raw === nothing ? nothing : _rows_to_mat(r0m_raw),
        r1_max = r1m_raw === nothing ? nothing : Float64.(collect(r1m_raw)),
        min_width_mev = mw_raw === nothing ? nothing : Float64(mw_raw),
    )
end

function to_dict(rxn::Reaction)
    pairs = reaction_pairs(rxn)
    pair_idx(p) = findfirst(==(p), pairs)::Int
    return Dict{String, Any}(
        "channel_radius_fm" => rxn.channel_radius_fm,
        "separation_energy_mev" => rxn.separation_energy_mev,
        "pairs" => [to_dict(p) for p in pairs],
        "channels" => [
            Dict{String, Any}(
                "label" => c.label,
                "pair" => pair_idx(c.pair),
                "ell" => c.ell,
                "channel_spin" => c.channel_spin,
            )
                for c in rxn.channels
        ],
        "levels" => [to_dict(l) for l in rxn.levels],
        "backgrounds" => [to_dict(b) for b in rxn.backgrounds],
        "boundary_conditions" => rxn.boundary_conditions === nothing ? nothing : [
                Dict{String, Any}("jpi" => jpi, "channel" => lbl, "value" => val)
                for ((jpi, lbl), val) in sort!(collect(rxn.boundary_conditions); by = first)
            ],
        "parameters" => String(rxn.parameters),
    )
end

function reaction_from_dict(d::AbstractDict; zero_based::Bool = false)
    pairs = [_pair_from_dict(p) for p in d["pairs"]]
    chs = [
        ReactionChannel(
            c["label"],
            pairs[zero_based ? Int(c["pair"]) + 1 : Int(c["pair"])],
            c["ell"],
            c["channel_spin"],
        )
            for c in d["channels"]
    ]
    bcs_raw = get(d, "boundary_conditions", nothing)
    bcs = if bcs_raw === nothing
        nothing
    else
        Dict((String(b["jpi"]), String(b["channel"])) => Float64(b["value"]) for b in bcs_raw)
    end
    return Reaction(
        d["channel_radius_fm"],
        d["separation_energy_mev"];
        channels = chs,
        levels = [_level_from_dict(l) for l in d["levels"]],
        boundary_conditions = bcs,
        parameters = Symbol(get(d, "parameters", "formal")),
        backgrounds = [_background_from_dict(b) for b in get(d, "backgrounds", Any[])],
    )
end

function reaction_from_file(path::AbstractString; zero_based::Bool = false)
    return reaction_from_dict(JSON.parsefile(path); zero_based = zero_based)
end
