# Observed (Brune) level energies, partial widths, and formal <-> observed Reaction maps.

const _OBSERVED_DERIVATIVE_STEP_MEV = 1.0e-4
const _OBSERVED_ENERGY_TOLERANCE = 1.0e-12
const _OBSERVED_MAX_ITERATIONS = 200

"""
    ObservedLevel

Observed (Brune) parameters of one level. Access `.total_width_kev` or call
`total_width_kev(level)` for the open-channel partial width sum in keV.
"""
struct ObservedLevel
    index::Int
    jpi::String
    kind::Symbol
    formal_energy_mev::Float64
    energy_mev::Float64
    widths_kev::Dict{String, Union{Nothing, Float64}}
    amplitudes::Dict{String, Float64}
    converged::Bool
end

"""
    total_width_kev(level::ObservedLevel) -> Float64

Return the sum of open-channel observed partial widths of `level` in keV.
"""
function total_width_kev(level::ObservedLevel)
    acc = 0.0
    for w in values(level.widths_kev)
        w === nothing || (acc += w)
    end
    return acc
end

function Base.getproperty(level::ObservedLevel, s::Symbol)
    s === :total_width_kev && return total_width_kev(level)
    return getfield(level, s)
end

function Base.propertynames(level::ObservedLevel, private::Bool = false)
    return (:index, :jpi, :kind, :formal_energy_mev, :energy_mev, :widths_kev, :amplitudes, :converged, :total_width_kev)
end

"""
    shift_and_penetrability(rxn::Reaction, label, energy_mev) -> (S_c, P_c)

Return shift factor `S_c` and penetrability `P_c` of channel `label` at
excitation energy `energy_mev` (MeV). Returns `P_c = 0.0` at or below threshold.
"""
function shift_and_penetrability(rxn::Reaction, label::AbstractString, energy_mev::Real)
    ch = find_channel(rxn, label)
    ecm = Float64(energy_mev) - effective_separation_energy(ch.pair, rxn)
    radius = effective_channel_radius(ch.pair, rxn)
    pair = to_spec(ch.pair)
    if ecm > 0.0
        p, s = _open_channel_p_and_s(pair, ecm, radius, ch.ell)
        return Float64(s), Float64(p)
    end
    return Float64(_closed_channel_s(pair, min(ecm, -1.0e-9), radius, ch.ell)), 0.0
end

function _sector_background_arrays(sector::Sector)
    bg = sector.background
    bg === nothing && return nothing, nothing, 0.0
    n_ch = length(sector.channels)
    ch_pos = Dict(ch.label => idx for (idx, ch) in enumerate(sector.channels))
    bg_idx = Int[ch_pos[lbl] for lbl in bg.channels]
    r0 = zeros(Float64, n_ch, n_ch)
    r0[bg_idx, bg_idx] = bg.r0
    r1_diag = if bg.r1 === nothing
        nothing
    else
        v = zeros(Float64, n_ch)
        v[bg_idx] = bg.r1
        v
    end
    return r0, r1_diag, bg.reference_energy_mev
end

"""
    brune_from_formal(e, gamma, b, shift_of, ranks; r0=nothing, r1_diag=nothing, reference_energy_mev=0.0)

Solve the self-consistent Brune eigenvalue equations for levels at 1-based sorted
energy ranks `ranks`. Returns a vector of `(energy_mev, amplitudes, converged)`.
"""
function brune_from_formal(
        e::AbstractVector{Float64},
        gamma::AbstractMatrix{Float64},
        b::AbstractVector{Float64},
        shift_of::Function,
        ranks::AbstractVector{Int};
        r0::Union{Nothing, AbstractMatrix{Float64}} = nothing,
        r1_diag::Union{Nothing, AbstractVector{Float64}} = nothing,
        reference_energy_mev::Float64 = 0.0,
    )
    n_ch = length(b)
    eye_c = Matrix{Float64}(I, n_ch, n_ch)
    diag_e = Matrix{Float64}(Diagonal(e))

    function background_matrix(x::Float64)
        (r0 === nothing && r1_diag === nothing) && return nothing
        r_bg = r0 === nothing ? zeros(Float64, n_ch, n_ch) : copy(r0)
        if r1_diag !== nothing
            r_bg .+= (x - reference_energy_mev) .* Diagonal(r1_diag)
        end
        return r_bg
    end

    function cal_matrix(x::Float64)
        s_minus_b = Float64.(shift_of(x)) .- b
        r_bg = background_matrix(x)
        if r_bg === nothing
            cal = diag_e .- transpose(gamma) * (s_minus_b .* gamma)
            return 0.5 .* (cal .+ transpose(cal)), nothing
        end
        m_bg = eye_c .- r_bg .* transpose(s_minus_b)
        dressed = m_bg \ gamma
        cal = diag_e .- transpose(gamma) * (s_minus_b .* dressed)
        return 0.5 .* (cal .+ transpose(cal)), m_bg
    end

    function residual(x::Float64, rank::Int)
        cal, _ = cal_matrix(x)
        return Float64(eigvals(Symmetric(cal))[rank]) - x
    end

    tight(step::Float64, x::Float64) = abs(step) < _OBSERVED_ENERGY_TOLERANCE * max(1.0, abs(x))

    order = sortperm(e; alg = MergeSort)
    start = e[order]
    out = Tuple{Float64, Vector{Float64}, Bool}[]

    for rank in ranks
        x = Float64(start[rank])
        converged = false
        for _ in 1:_OBSERVED_MAX_ITERATIONS
            step = residual(x, rank)
            x += step
            if tight(step, x)
                converged = true
                break
            end
        end
        if !converged
            x0 = Float64(start[rank])
            x1 = x0 + 1.0e-3
            f0 = residual(x0, rank)
            f1 = residual(x1, rank)
            for _ in 1:_OBSERVED_MAX_ITERATIONS
                f1 == f0 && break
                x_new = x1 - f1 * (x1 - x0) / (f1 - f0)
                x0, f0 = x1, f1
                x1 = x_new
                f1 = residual(x1, rank)
                if tight(f1, x1)
                    converged = true
                    break
                end
            end
            x = x1
        end
        cal, m_bg = cal_matrix(x)
        eig = eigen(Symmetric(cal))
        vecs = eig.vectors
        sgn = vecs[order[rank], rank] >= 0.0 ? 1.0 : -1.0
        vec_r = vecs[:, rank] .* sgn
        amp = Vector{Float64}(gamma * vec_r)
        if m_bg !== nothing
            amp = Vector{Float64}(m_bg \ amp)
        end
        push!(out, (x, amp, converged))
    end
    return out
end

function _boundary_vector(rxn::Reaction, sector::Sector)
    return Float64[_derive_boundary_condition(rxn, c, sector) for c in sector.channels]
end

function _changed_level(lvl::Level, energy_mev::Float64, widths::Dict{String, Width})
    return Level(lvl.jpi, energy_mev, widths; fixed = lvl.fixed, kind = lvl.kind)
end

function _observed_widths_dict(
        rxn::Reaction,
        sector::Sector,
        energy_mev::Float64,
        amplitudes::Dict{String, Float64},
    )
    _, r1_diag, _ = _sector_background_arrays(sector)
    b = r1_diag === nothing ? nothing : _boundary_vector(rxn, sector)
    labels = String[c.label for c in sector.channels]
    label_idx = Dict(lab => idx for (idx, lab) in enumerate(labels))
    denom = 1.0
    for (lbl, g) in amplitudes
        shift, slope = shift_and_slope(rxn, find_channel(rxn, lbl), energy_mev)
        eff_slope = slope
        if r1_diag !== nothing && b !== nothing && haskey(label_idx, lbl)
            idx = label_idx[lbl]
            eff_slope += r1_diag[idx] * (shift - b[idx])^2
        end
        denom += g * g * eff_slope
    end
    widths = Dict{String, Union{Nothing, Float64}}()
    for (lbl, g) in amplitudes
        _, p = shift_and_penetrability(rxn, lbl, energy_mev)
        widths[lbl] = p == 0.0 ? nothing : (2.0 * p * g * g / denom) * 1.0e3
    end
    return widths
end

function _given_observed_levels(rxn::Reaction)
    formal = to_formal(rxn)
    sectors_by_jpi = Dict(s.jpi => s for s in reaction_sectors(rxn))
    out = ObservedLevel[]
    for (k, lvl) in enumerate(rxn.levels)
        sec = sectors_by_jpi[spin_parity(lvl)]
        named = observed_amplitudes(lvl, rxn)
        any(!=(0.0), values(named)) || continue
        amplitudes = Dict{String, Float64}(c.label => get(named, c.label, 0.0) for c in sec.channels)
        push!(
            out,
            ObservedLevel(
                k,
                format_jpi(sec.jpi),
                lvl.kind,
                formal.levels[k].energy_mev,
                lvl.energy_mev,
                _observed_widths_dict(rxn, sec, lvl.energy_mev, amplitudes),
                amplitudes,
                true,
            ),
        )
    end
    sort!(out; by = o -> o.energy_mev)
    return out
end

"""
    observed_levels(rxn::Reaction) -> Vector{ObservedLevel}

Compute the observed (Brune) energies, amplitudes, and partial widths of every
coupled level in `rxn`, sorted by ascending observed energy.
"""
function observed_levels(rxn::Reaction)
    rxn.parameters === :observed && return _given_observed_levels(rxn)
    position = Dict{UInt, Int}(objectid(lvl) => k for (k, lvl) in enumerate(rxn.levels))
    out = ObservedLevel[]

    for sec in reaction_sectors(rxn)
        isempty(sec.levels) && continue
        jpi = format_jpi(sec.jpi)
        labels = String[c.label for c in sec.channels]
        n_ch = length(labels)
        n_sec_lvl = length(sec.levels)
        all_amps = Matrix{Float64}(undef, n_ch, n_sec_lvl)
        for (j, lvl) in enumerate(sec.levels), (i, ch) in enumerate(sec.channels)
            all_amps[i, j] = haskey(lvl.widths, ch.label) ?
                _resolve_width(
                    lvl.widths[ch.label],
                    lvl,
                    ch,
                    to_spec(ch.pair),
                    effective_separation_energy(ch.pair, rxn),
                    effective_channel_radius(ch.pair, rxn),
                ) : 0.0
        end

        keep = Int[j for j in 1:n_sec_lvl if any(!=(0.0), view(all_amps, :, j))]
        isempty(keep) && continue
        levels = sec.levels[keep]
        gamma = all_amps[:, keep]
        e = Float64[lvl.energy_mev for lvl in levels]
        b = _boundary_vector(rxn, sec)
        r0, r1_diag, ref_e = _sector_background_arrays(sec)

        shift_of(x::Float64) = Float64[shift_and_penetrability(rxn, lab, x)[1] for lab in labels]
        perm = sortperm(e; alg = MergeSort)
        rank_of = invperm(perm)
        n_keep = length(levels)
        solved = brune_from_formal(
            e,
            gamma,
            b,
            shift_of,
            rank_of;
            r0 = r0,
            r1_diag = r1_diag,
            reference_energy_mev = ref_e,
        )

        h = _OBSERVED_DERIVATIVE_STEP_MEV
        for (k, (x, g, converged)) in enumerate(solved)
            s_at = shift_of(x)
            slope = (shift_of(x + h) .- shift_of(x - h)) ./ (2.0 * h)
            denom = 1.0 + sum(g[i]^2 * slope[i] for i in 1:n_ch)
            if r1_diag !== nothing
                denom += sum(r1_diag[i] * ((s_at[i] - b[i]) * g[i])^2 for i in 1:n_ch)
            end
            widths = Dict{String, Union{Nothing, Float64}}()
            amps = Dict{String, Float64}()
            for (i, lab) in enumerate(labels)
                _, p = shift_and_penetrability(rxn, lab, x)
                widths[lab] = p == 0.0 ? nothing : (2.0 * p * g[i]^2 / denom) * 1.0e3
                amps[lab] = g[i]
            end
            push!(
                out,
                ObservedLevel(
                    position[objectid(levels[k])],
                    jpi,
                    levels[k].kind,
                    e[k],
                    x,
                    widths,
                    amps,
                    converged,
                ),
            )
        end
    end

    sort!(out; by = o -> o.energy_mev)
    return out
end

"""
    to_formal(rxn::Reaction) -> Reaction

Convert an observed `Reaction` to formal R-matrix parameters via Brune's inverse map.
"""
function to_formal(rxn::Reaction)
    rxn.parameters === :formal && return rxn
    position = Dict{UInt, Int}(objectid(lvl) => k for (k, lvl) in enumerate(rxn.levels))
    new_levels = Dict{Int, Level}()
    conditions = BoundaryConditions()

    for sec in reaction_sectors(rxn)
        jpi = format_jpi(sec.jpi)
        labels = String[c.label for c in sec.channels]
        b = _boundary_vector(rxn, sec)
        for (lab, bv) in zip(labels, b)
            conditions[(jpi, lab)] = bv
        end
        isempty(sec.levels) && continue

        n_ch = length(labels)
        n_lvl = length(sec.levels)
        named = [observed_amplitudes(lvl, rxn) for lvl in sec.levels]
        g = Float64[get(named[j], labels[i], 0.0) for i in 1:n_ch, j in 1:n_lvl]
        e = Float64[lvl.energy_mev for lvl in sec.levels]
        shifts = Matrix{Float64}(undef, n_ch, n_lvl)
        slopes = Matrix{Float64}(undef, n_ch, n_lvl)
        for j in 1:n_lvl, i in 1:n_ch
            sh, sl = shift_and_slope(rxn, sec.channels[i], sec.levels[j].energy_mev)
            shifts[i, j] = sh
            slopes[i, j] = sl
        end
        r0, r1_diag, ref_e = _sector_background_arrays(sec)
        m_mat, n_mat = brune_matrices(
            e, g, shifts, slopes, b;
            r0 = r0, r1_diag = r1_diag, reference_energy_mev = ref_e,
        )
        n_sym = Symmetric(0.5 .* (n_mat .+ transpose(n_mat)))
        issuccess(cholesky(n_sym; check = false)) || throw(
            ArgumentError(
                "no formal parameters have the observed parameters of Jpi $(jpi): Brune matrix N is not positive definite"
            )
        )
        eig = eigen(Symmetric(0.5 .* (m_mat .+ transpose(m_mat))), n_sym)
        formal_e = eig.values
        vectors = eig.vectors
        g_eff = brune_effective_amplitudes(
            e, g, shifts, b;
            r0 = r0, r1_diag = r1_diag, reference_energy_mev = ref_e,
        )
        formal_g = g_eff * vectors

        for (rank, k) in enumerate(sortperm(e; alg = MergeSort))
            sgn = vectors[k, rank] >= 0.0 ? 1.0 : -1.0
            widths = Dict{String, Width}(
                lab => Amplitude(sgn * formal_g[c, rank]) for (c, lab) in enumerate(labels)
            )
            lvl = sec.levels[k]
            new_levels[position[objectid(lvl)]] = _changed_level(lvl, formal_e[rank], widths)
        end
    end

    ordered = Level[new_levels[k] for k in 1:length(rxn.levels)]
    return Reaction(
        rxn.channel_radius_fm,
        rxn.separation_energy_mev;
        channels = rxn.channels,
        levels = ordered,
        boundary_conditions = conditions,
        parameters = :formal,
        backgrounds = rxn.backgrounds,
    )
end

"""
    to_observed(rxn::Reaction) -> Reaction

Convert a formal `Reaction` to observed (Brune) parameters while preserving boundary conditions.
"""
function to_observed(rxn::Reaction)
    rxn.parameters === :observed && return rxn
    position = Dict{UInt, Int}(objectid(lvl) => k for (k, lvl) in enumerate(rxn.levels))
    new_levels = Dict{Int, Level}()
    conditions = BoundaryConditions()

    for sec in reaction_sectors(rxn)
        jpi = format_jpi(sec.jpi)
        labels = String[c.label for c in sec.channels]
        b = _boundary_vector(rxn, sec)
        for (lab, bv) in zip(labels, b)
            conditions[(jpi, lab)] = bv
        end
        isempty(sec.levels) && continue

        n_ch = length(labels)
        n_lvl = length(sec.levels)
        gamma = Matrix{Float64}(undef, n_ch, n_lvl)
        for (j, lvl) in enumerate(sec.levels), (i, ch) in enumerate(sec.channels)
            gamma[i, j] = haskey(lvl.widths, ch.label) ?
                _resolve_width(
                    lvl.widths[ch.label],
                    lvl,
                    ch,
                    to_spec(ch.pair),
                    effective_separation_energy(ch.pair, rxn),
                    effective_channel_radius(ch.pair, rxn),
                ) : 0.0
        end
        e = Float64[lvl.energy_mev for lvl in sec.levels]
        r0, r1_diag, ref_e = _sector_background_arrays(sec)
        shift_of(x::Float64) = Float64[channel_shift(rxn, ch, x) for ch in sec.channels]
        solved = brune_from_formal(
            e,
            gamma,
            b,
            shift_of,
            collect(1:n_lvl);
            r0 = r0,
            r1_diag = r1_diag,
            reference_energy_mev = ref_e,
        )

        for (rank, k) in enumerate(sortperm(e; alg = MergeSort))
            x, g, converged = solved[rank]
            lvl = sec.levels[k]
            if !converged
                @warn "observed energy of Jpi $(jpi) level at $(lvl.energy_mev) MeV did not converge"
            end
            widths = Dict{String, Width}(lab => Amplitude(g[c]) for (c, lab) in enumerate(labels))
            new_levels[position[objectid(lvl)]] = _changed_level(lvl, x, widths)
        end
    end

    ordered = Level[new_levels[k] for k in 1:length(rxn.levels)]
    return Reaction(
        rxn.channel_radius_fm,
        rxn.separation_energy_mev;
        channels = rxn.channels,
        levels = ordered,
        boundary_conditions = conditions,
        parameters = :observed,
        backgrounds = rxn.backgrounds,
    )
end
