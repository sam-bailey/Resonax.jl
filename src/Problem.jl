# A reaction compiled together with datasets: the flat free-parameter vector, its
# bounds and scales, the data groups, chi-squared and the penalised fit objective.

"""The fold methods of a 1-D energy resolution."""
const FOLD_METHODS = (:analytic, :quadrature)

# Default scale of a free parameter: energies in units of 10 keV, amplitudes in units
# of a tenth of the Wigner limit of their channel, and smooth background terms.
const _ENERGY_SCALE_MEV = 0.01
const _AMPLITUDE_SCALE_FRACTION = 0.1
const _R0_SCALE = 0.25
const _R1_SCALE = 0.1

const _EnergyFold = Union{Nothing, EnergyConvolution, AnalyticFold, UnfoldedBatch}

# Points that are evaluated together: one dataset, or several datasets that share
# one analytic fold window or one unfolded T-matrix pass. Values and sigma are in
# barn. `members` gives each dataset index and its slice of the group.
struct _Group
    members::Vector{Tuple{Int, UnitRange{Int}}}
    exit_pair::Int
    energies_mev::Vector{Float64}
    theta_deg::Vector{Float64}
    values::Vector{Float64}
    sigma::Vector{Float64}
    acceptance::Union{Nothing, AngularAcceptance}
    fold::_EnergyFold
    kernel::Union{Nothing, ResolutionKernel2D}
end

"""
    Report

A comparison of a prediction with data: chi-squared with its degrees of freedom,
the residuals (prediction - value, in the dataset unit) and the pulls
(residual / sigma) of each point, in total and for each dataset.
"""
struct Report
    chi2::Float64
    dof::Int
    residuals::Vector{Float64}
    pulls::Vector{Float64}
    per_dataset::Vector{Pair{String, Report}}
end

"""Return `chi2 / dof` of `r`, or `NaN` when `dof == 0`."""
reduced_chi2(r::Report) = r.dof > 0 ? r.chi2 / r.dof : NaN

function Base.show(io::IO, ::MIME"text/plain", r::Report)
    print(io, "chi2/dof = ", round(r.chi2; sigdigits = 6), "/", r.dof)
    print(io, " (reduced chi2 = ", round(reduced_chi2(r); sigdigits = 4), ")")
    if !isempty(r.pulls)
        worst = argmax(abs.(r.pulls))
        print(io, "\n  worst pull: ", round(r.pulls[worst]; sigdigits = 3), " (point ", worst, ")")
    end
    for (name, sub) in r.per_dataset
        print(io, "\n  ", name, ": chi2 = ", round(sub.chi2; sigdigits = 6), " for ", sub.dof, " points")
    end
    return nothing
end

"""
    Problem(reaction, datasets; fold=:analytic, fold_options=AnalyticFoldOptions(), quadrature_points=8, kernel_points=5)

A `Reaction` compiled together with `Dataset`s. The free parameters are the
energies, amplitudes and smooth background entries that the reaction does not fix,
in the form that the reaction gives them (`:formal` or `:observed`). They form one
flat vector `x` in physical units (MeV for energies, MeV^1/2 for amplitudes).

`Problem` uses the reaction as given. It adds no background and no bounds: use
`with_background` and `with_default_constraints` first.

`fold` sets how a 1-D energy resolution is folded:

- `:analytic` (default): fold the poles in closed form and sample only a smooth
  remainder (`build_analytic_fold`). Overlapping datasets share one window.
- `:quadrature`: use `quadrature_points` Gauss-Hermite nodes for each point. The
  nodes can miss a narrow level.

A correlated `(E, theta)` kernel uses `kernel_points` nodes on each axis under
`:quadrature`. The angular acceptance needs no nodes.

The fields `x0`, `lower`, `upper`, `scale` and `names` describe the free
parameters. Functions of `x` (`chi2`, `value_and_gradient`, `residuals`,
`predict`) accept any `T <: Real`, so `ForwardDiff` can differentiate them.
"""
struct Problem
    reaction::Reaction
    datasets::Vector{Dataset}
    fold::Symbol
    spec::ProblemSpec
    params0::Params{Float64}
    free_index::Vector{Int}
    x0::Vector{Float64}
    lower::Vector{Float64}
    upper::Vector{Float64}
    scale::Vector{Float64}
    names::Vector{String}
    groups::Vector{_Group}
    smoothness_specs::Vector{SectorSmoothnessSpec}
    smoothness_arrays::Vector{SectorSmoothnessArrays}
end

function Problem(
        reaction::Reaction,
        datasets::AbstractVector{Dataset};
        fold::Symbol = :analytic,
        fold_options::AnalyticFoldOptions = AnalyticFoldOptions(),
        quadrature_points::Integer = 8,
        kernel_points::Integer = 5,
    )
    ds = collect(Dataset, datasets)
    isempty(ds) && throw(ArgumentError("a Problem needs at least one Dataset"))
    fold in FOLD_METHODS || throw(ArgumentError("fold must be one of $(FOLD_METHODS), got $(repr(fold))"))
    n_pairs = length(reaction_pairs(reaction))
    for d in ds
        1 <= d.exit_pair <= n_pairs || throw(
            ArgumentError("dataset $(repr(d.label)) has exit_pair=$(d.exit_pair); the reaction has $(n_pairs) particle pairs")
        )
    end
    e_range = _problem_energy_range(ds, max(Int(quadrature_points), Int(kernel_points)))
    spec, params0 = compile_reaction(reaction; energy_range_mev = e_range)
    _check_formal(reaction, spec, params0)

    free = _flatten_bool(_free_mask(spec))
    free_index = findall(free)
    flat0 = _flatten(params0)
    lower, upper = _parameter_bounds(spec)
    names = _parameter_names(spec, params0)
    scale = _flatten(_default_scale(spec))

    groups = _build_groups(
        spec,
        ds;
        fold = fold,
        options = fold_options,
        quadrature_points = Int(quadrature_points),
        kernel_points = Int(kernel_points),
        fitted = (params0, _formal_free_mask(spec)),
    )
    sm_specs, sm_arrays = build_background_smoothness(reaction, spec, _data_window(ds))
    return Problem(
        reaction,
        ds,
        fold,
        spec,
        params0,
        free_index,
        flat0[free_index],
        lower[free_index],
        upper[free_index],
        scale[free_index],
        names[free_index],
        groups,
        sm_specs,
        sm_arrays,
    )
end

function Base.show(io::IO, p::Problem)
    print(io, "Problem(", n_free(p), " free parameters, ", n_points(p), " points, fold=:", p.fold, ")")
    return nothing
end

"""Return the number of free parameters of `p`."""
n_free(p::Problem) = length(p.x0)

"""Return the number of data points of `p`."""
n_points(p::Problem) = sum(n_points, p.datasets)

"""Return the degrees of freedom of `p`: points less free parameters, at least 0."""
dof(p::Problem) = max(n_points(p) - n_free(p), 0)

# --------------------------------------------------------------------------
# Flat parameter layout. Each sector gives its energies, then its amplitudes
# channel by channel (all levels of channel 1, then channel 2, ...), then the R0
# upper triangle, then the R1 diagonal.
# --------------------------------------------------------------------------

function _flatten(params::Params{T}) where {T}
    out = T[]
    for s in params.sectors
        append!(out, s.energies_mev)
        n_ch, n_lvl = size(s.gammas)
        for c in 1:n_ch, l in 1:n_lvl
            push!(out, s.gammas[c, l])
        end
        append!(out, s.r0_triu)
        append!(out, s.r1_diag)
    end
    return out
end

function _flatten_bool(mask::Vector{<:NamedTuple})
    out = Bool[]
    for s in mask
        append!(out, s.energies_mev)
        n_ch, n_lvl = size(s.gammas)
        for c in 1:n_ch, l in 1:n_lvl
            push!(out, s.gammas[c, l])
        end
        append!(out, s.r0_triu)
        append!(out, s.r1_diag)
    end
    return out
end

"""
    params_at(p::Problem, x::AbstractVector) -> Params

Return the compiled `Params` at the free-parameter vector `x`, in the form of the
reaction. The element type follows `x`, so a `ForwardDiff.Dual` vector gives
`Params` of `Dual`.
"""
function params_at(p::Problem, x::AbstractVector{T}) where {T <: Real}
    length(x) == n_free(p) || throw(DimensionMismatch("x must have length $(n_free(p)), got $(length(x))"))
    FT = float(T)
    flat = Vector{FT}(undef, sum(_sector_length, p.params0.sectors; init = 0))
    k = 0
    for s in p.params0.sectors
        for v in s.energies_mev
            flat[k += 1] = v
        end
        n_ch, n_lvl = size(s.gammas)
        for c in 1:n_ch, l in 1:n_lvl
            flat[k += 1] = s.gammas[c, l]
        end
        for v in s.r0_triu
            flat[k += 1] = v
        end
        for v in s.r1_diag
            flat[k += 1] = v
        end
    end
    for (j, i) in enumerate(p.free_index)
        flat[i] = x[j]
    end
    sectors = Vector{SectorParams{FT}}(undef, length(p.params0.sectors))
    k = 0
    for (idx, s) in enumerate(p.params0.sectors)
        n_lvl = length(s.energies_mev)
        n_ch = size(s.gammas, 1)
        energies = flat[(k + 1):(k + n_lvl)]
        k += n_lvl
        gammas = Matrix{FT}(undef, n_ch, n_lvl)
        for c in 1:n_ch, l in 1:n_lvl
            gammas[c, l] = flat[k += 1]
        end
        r0 = flat[(k + 1):(k + length(s.r0_triu))]
        k += length(s.r0_triu)
        r1 = flat[(k + 1):(k + length(s.r1_diag))]
        k += length(s.r1_diag)
        sectors[idx] = SectorParams{FT}(energies, gammas, r0, r1, s.observed)
    end
    return Params{FT}(sectors)
end

params_at(p::Problem) = p.params0

_sector_length(s::SectorParams) = length(s.energies_mev) + length(s.gammas) + length(s.r0_triu) + length(s.r1_diag)

function _free_mask(spec::ProblemSpec)
    return [
        (
            energies_mev = copy(s.free_energies),
            gammas = copy(s.free_amplitudes),
            r0_triu = copy(s.free_r0_triu),
            r1_diag = copy(s.free_r1_diag),
        ) for s in spec.sectors
    ]
end

# A 0/1 `Params` that marks the formal parameters that can change. In an observed
# sector every formal level parameter changes if any observed level or background
# parameter is free, because the map to formal parameters mixes the levels.
function _formal_free_mask(spec::ProblemSpec)
    sectors = SectorParams{Float64}[]
    for s in spec.sectors
        e = Float64.(s.free_energies)
        g = Float64.(s.free_amplitudes)
        r0 = Float64.(s.free_r0_triu)
        r1 = Float64.(s.free_r1_diag)
        if s.observed
            floats = any(s.free_energies) || any(s.free_amplitudes) || any(s.free_r0_triu) || any(s.free_r1_diag)
            fill!(e, floats)
            fill!(g, floats)
        end
        push!(sectors, SectorParams{Float64}(e, g, r0, r1, false))
    end
    return Params{Float64}(sectors)
end

function _check_formal(reaction::Reaction, spec::ProblemSpec, params0::Params{Float64})
    any(s -> s.observed, params0.sectors) || return nothing
    formal = formal_params(spec, params0)
    for (sector, sp) in zip(reaction_sectors(reaction), formal.sectors)
        if !(all(isfinite, sp.energies_mev) && all(isfinite, sp.gammas))
            throw(
                ArgumentError(
                    "no formal parameters have the observed parameters of J^pi $(format_jpi(sector.jpi)): " *
                        "Brune's matrix N is not positive definite. Make the observed amplitudes smaller."
                )
            )
        end
    end
    return nothing
end

function _parameter_bounds(spec::ProblemSpec)
    lo = Float64[]
    hi = Float64[]
    for s in spec.sectors
        append!(lo, first.(s.energy_bounds))
        append!(hi, last.(s.energy_bounds))
        n_ch, n_lvl = size(s.amplitude_max)
        for c in 1:n_ch, l in 1:n_lvl
            push!(lo, -s.amplitude_max[c, l])
            push!(hi, s.amplitude_max[c, l])
        end
        append!(lo, .-s.r0_max_triu)
        append!(hi, s.r0_max_triu)
        append!(lo, zeros(length(s.r1_max_diag)))
        append!(hi, s.r1_max_diag)
    end
    return lo, hi
end

function _sector_jpi_label(s::SectorSpec)
    j = iseven(s.twice_j) ? string(s.twice_j ÷ 2) : "$(s.twice_j)/2"
    return j * (s.parity > 0 ? "+" : "-")
end

function _parameter_names(spec::ProblemSpec, params0::Params{Float64})
    names = String[]
    for (s, sp) in zip(spec.sectors, params0.sectors)
        jpi = _sector_jpi_label(s)
        label = [
            "$(jpi) $(kind === :resonance ? "" : string(kind, " "))level at $(round(e; sigdigits = 4)) MeV"
                for (kind, e) in zip(s.kinds, sp.energies_mev)
        ]
        append!(names, ["$(l): energy" for l in label])
        for (ell, twice_s) in zip(s.ells, s.twice_channel_spins)
            append!(names, ["$(l): width (l=$(ell), s=$(twice_s)/2)" for l in label])
        end
        if s.has_background
            ch = isempty(s.channel_labels) ?
                ["l=$(ell), s=$(ts)/2" for (ell, ts) in zip(s.ells, s.twice_channel_spins)] : s.channel_labels
            rows, cols = triu_indices(length(ch))
            for (r, c) in zip(rows, cols)
                push!(names, r == c ? "$(jpi) background R0 ($(ch[r]))" : "$(jpi) background R0 ($(ch[r]), $(ch[c]))")
            end
            if s.has_background_slope
                append!(names, ["$(jpi) background R1 ($(c))" for c in ch])
            end
        end
    end
    return names
end

function _background_scale(bounds::AbstractVector{Float64}, base::Float64)
    return Float64[isfinite(b) && b > 0.0 ? max(min(base, 0.25 * b), 1.0e-6) : base for b in bounds]
end

function _default_scale(spec::ProblemSpec)
    sectors = SectorParams{Float64}[]
    for s in spec.sectors
        wigner = Float64[
            sqrt(3.0 * HBAR_C_MEV_FM^2 / (2.0 * spec.pairs[p].reduced_mass_mev * spec.pairs[p].channel_radius_fm^2))
                for p in s.pair_indices
        ]
        n_lvl = length(s.kinds)
        push!(
            sectors,
            SectorParams{Float64}(
                fill(_ENERGY_SCALE_MEV, n_lvl),
                repeat(_AMPLITUDE_SCALE_FRACTION .* wigner, 1, n_lvl),
                _background_scale(s.r0_max_triu, _R0_SCALE),
                _background_scale(s.r1_max_diag, _R1_SCALE),
                false,
            ),
        )
    end
    return Params{Float64}(sectors)
end

# --------------------------------------------------------------------------
# Data groups
# --------------------------------------------------------------------------

# The entrance c.m. energy range (MeV) that the Coulomb expansions must cover: the
# data energies, widened by the farthest Gauss-Hermite node with `n_nodes` nodes.
# The range stays above half the lowest data energy.
function _problem_energy_range(datasets::Vector{Dataset}, n_nodes::Int)
    reach = maximum(abs, gauss_hermite_prob(n_nodes)[1])
    lowest, lo, hi = Inf, Inf, -Inf
    for d in datasets
        σ = _resolution_rows(d).energy_sigma_mev
        lowest = min(lowest, minimum(d.energies_mev))
        lo = min(lo, minimum(d.energies_mev .- reach .* σ))
        hi = max(hi, maximum(d.energies_mev .+ reach .* σ))
    end
    lowest > 0.0 || throw(ArgumentError("dataset energies must be above the entrance threshold"))
    lo = max(lo, 0.5 * lowest)
    if hi - lo < 1.0e-3 * hi
        lo, hi = lo - 5.0e-4 * hi, hi + 5.0e-4 * hi
    end
    return lo, hi
end

function _resolution_rows(d::Dataset)
    n = n_points(d)
    d.resolution === nothing && return (
        energy_sigma_mev = zeros(n),
        angle_half_width_deg = nothing,
        angle_sigma_deg = nothing,
        correlation = zeros(n),
    )
    return per_point(d.resolution, n)
end

# A dataset with no energy or angle resolution to convolve.
_is_unfolded(r) = r.angle_sigma_deg === nothing && !any(>(0.0), r.energy_sigma_mev)

function _values_in_barn(d::Dataset)
    n = n_points(d)
    has_values(d) || return zeros(n), ones(n)
    factor = _unit_scale(:barn) / _unit_scale(d.unit)
    return d.values .* factor, d.sigma .* factor
end

# Whether the analytic fold can evaluate `d` on one window with `cluster`.
function _mergeable(spec::ProblemSpec, cluster::Vector{Dataset}, d::Dataset, options::AnalyticFoldOptions)
    rs = [_resolution_rows(c) for c in cluster]
    rd = _resolution_rows(d)
    (_is_unfolded(rd) || any(_is_unfolded, rs)) && return false
    (rd.angle_sigma_deg !== nothing || any(r -> r.angle_sigma_deg !== nothing, rs)) && return false
    any(r -> (r.angle_half_width_deg === nothing) != (rd.angle_half_width_deg === nothing), rs) && return false
    joined = (reduce(vcat, [c.energies_mev for c in cluster]), reduce(vcat, [r.energy_sigma_mev for r in rs]))
    return merge_energy_range(spec, joined, (d.energies_mev, rd.energy_sigma_mev); options = options)
end

function _joined(rows, key::Symbol)
    parts = [getfield(r, key) for r in rows]
    any(isnothing, parts) && return nothing
    return reduce(vcat, parts)
end

function _build_groups(
        spec::ProblemSpec,
        datasets::Vector{Dataset};
        fold::Symbol,
        options::AnalyticFoldOptions,
        quadrature_points::Int,
        kernel_points::Int,
        fitted::Tuple{Params{Float64}, Params{Float64}},
    )
    clusters = Vector{Int}[]
    unfolded_clusters = Dict{Bool, Vector{Int}}()
    for (i, d) in enumerate(datasets)
        rd = _resolution_rows(d)
        if _is_unfolded(rd)
            has_acc = rd.angle_half_width_deg !== nothing
            if haskey(unfolded_clusters, has_acc)
                push!(unfolded_clusters[has_acc], i)
            else
                group = [i]
                unfolded_clusters[has_acc] = group
                push!(clusters, group)
            end
        elseif fold === :analytic
            placed = false
            for cluster in clusters
                if _mergeable(spec, datasets[cluster], d, options)
                    push!(cluster, i)
                    placed = true
                    break
                end
            end
            placed || push!(clusters, [i])
        else
            push!(clusters, [i])
        end
    end

    groups = _Group[]
    for cluster in clusters
        unfolded_group = _is_unfolded(_resolution_rows(datasets[cluster[1]]))
        if unfolded_group && length(cluster) > 1
            cluster = sort(cluster; by = idx -> datasets[idx].exit_pair)
        end
        members = datasets[cluster]
        offsets = cumsum([0; [n_points(d) for d in members]])
        energies = reduce(vcat, [d.energies_mev for d in members])
        θ = reduce(vcat, [d.theta_deg for d in members])
        values = reduce(vcat, [_values_in_barn(d)[1] for d in members])
        σ = reduce(vcat, [_values_in_barn(d)[2] for d in members])
        rows = [_resolution_rows(d) for d in members]
        acceptance_width = _joined(rows, :angle_half_width_deg)
        energy_sigma = _joined(rows, :energy_sigma_mev)
        angle_sigma = _joined(rows, :angle_sigma_deg)

        acceptance = nothing
        if acceptance_width !== nothing
            check_acceptance_window(θ, acceptance_width)
            acceptance = angular_acceptance(acceptance_width)
        end
        convolution = nothing
        kernel = nothing
        if angle_sigma !== nothing
            correlation = _joined(rows, :correlation)
            if fold === :analytic
                analytic = build_analytic_fold(
                    spec, energies, θ, energy_sigma;
                    half_width_deg = acceptance_width,
                    angle_sigma_deg = angle_sigma,
                    correlation = correlation,
                    options = options,
                )
                convolution = prune_fixed_levels(spec, analytic, fitted...)
                acceptance = nothing
            else
                kernel = resolution_kernel_2d(energy_sigma, angle_sigma, correlation; n_points = kernel_points)
            end
        elseif any(>(0.0), energy_sigma)
            if fold === :analytic
                exit_rows = reduce(vcat, [fill(d.exit_pair, n_points(d)) for d in members])
                analytic = build_analytic_fold(
                    spec, energies, θ, energy_sigma;
                    half_width_deg = acceptance_width,
                    exit_pair_index = allequal(exit_rows) ? exit_rows[1] : exit_rows,
                    options = options,
                )
                convolution = prune_fixed_levels(spec, analytic, fitted...)
                acceptance = nothing
            else
                convolution = energy_convolution(energy_sigma; n_points = quadrature_points)
            end
        elseif unfolded_group && length(cluster) > 1
            convolution = UnfoldedBatch(energies, reduce(vcat, [fill(d.exit_pair, n_points(d)) for d in members]))
        end

        push!(
            groups,
            _Group(
                [(cluster[k], (offsets[k] + 1):offsets[k + 1]) for k in eachindex(cluster)],
                members[1].exit_pair,
                energies,
                θ,
                values,
                σ,
                acceptance,
                convolution,
                kernel,
            ),
        )
    end
    return groups
end

# --------------------------------------------------------------------------
# Functions of x
# --------------------------------------------------------------------------

# The cross section (barn) of one group.
function _predict_group(spec::ProblemSpec, params::Params, g::_Group)
    f = g.fold
    if f isa AnalyticFold
        return forward_analytic_fold(spec, params, f; exit_pair_index = g.exit_pair)
    elseif f isa UnfoldedBatch
        return forward_unfolded_batch(spec, params, f, g.theta_deg; acceptance = g.acceptance)
    end
    return forward(
        spec, params, g.energies_mev, g.theta_deg;
        exit_pair_index = g.exit_pair,
        acceptance = g.acceptance,
        convolution = f,
        kernel = g.kernel,
    )
end

function _require_values(p::Problem)
    missing_values = [isempty(d.label) ? string(i) : d.label for (i, d) in enumerate(p.datasets) if !has_values(d)]
    isempty(missing_values) || throw(ArgumentError("datasets $(missing_values) have no values; they can only be predicted"))
    return nothing
end

function _chi2_params(p::Problem, params::Params{T}) where {T}
    total = zero(float(T))
    for g in p.groups
        pred = _predict_group(p.spec, params, g)
        for i in eachindex(pred)
            total += abs2((pred[i] - g.values[i]) / g.sigma[i])
        end
    end
    return total
end

"""
    chi2(p::Problem, x=p.x0)

Return chi-squared at the free-parameter vector `x`.
"""
function chi2(p::Problem, x::AbstractVector{<:Real} = p.x0)
    _require_values(p)
    return _chi2_params(p, params_at(p, x))
end

"""
    value_and_gradient(p::Problem, x=p.x0) -> (chi2, gradient)

Return chi-squared and its `ForwardDiff` gradient with respect to `x`.
"""
function value_and_gradient(p::Problem, x::AbstractVector{<:Real} = p.x0)
    _require_values(p)
    return _value_and_gradient(y -> _chi2_params(p, params_at(p, y)), x)
end

function _value_and_gradient(f, x::AbstractVector{<:Real})
    xf = Vector{Float64}(x)
    result = DiffResults.GradientResult(xf)
    result = ForwardDiff.gradient!(result, f, xf)
    return DiffResults.value(result), DiffResults.gradient(result)
end

"""
    residuals(p::Problem, x=p.x0) -> Vector

Return the pulls `(prediction - value) / sigma` of every point, in dataset order.
"""
function residuals(p::Problem, x::AbstractVector{T} = p.x0) where {T <: Real}
    _require_values(p)
    params = params_at(p, x)
    out = [Vector{float(T)}(undef, n_points(d)) for d in p.datasets]
    for g in p.groups
        pred = _predict_group(p.spec, params, g)
        pulls = (pred .- g.values) ./ g.sigma
        for (idx, part) in g.members
            out[idx] = pulls[part]
        end
    end
    return reduce(vcat, out)
end

"""
    predict(p::Problem, x=p.x0) -> Vector{Vector}

Return the predicted cross section of each dataset at `x`, in the dataset unit.
"""
function predict(p::Problem, x::AbstractVector{T} = p.x0) where {T <: Real}
    params = params_at(p, x)
    out = [Vector{float(T)}(undef, n_points(d)) for d in p.datasets]
    for g in p.groups
        pred = _predict_group(p.spec, params, g)
        for (idx, part) in g.members
            factor = _unit_scale(p.datasets[idx].unit) / _unit_scale(:barn)
            out[idx] = pred[part] .* factor
        end
    end
    return out
end

"""
    report(p::Problem, x=p.x0) -> Report

Return chi-squared, residuals and pulls at `x`, in total and for each dataset.
"""
function report(p::Problem, x::AbstractVector{<:Real} = p.x0)
    _require_values(p)
    predictions = predict(p, Vector{Float64}(x))
    per_dataset = Pair{String, Report}[]
    all_res = Float64[]
    all_pulls = Float64[]
    for (i, (d, pred)) in enumerate(zip(p.datasets, predictions))
        res = pred .- d.values
        pulls = res ./ d.sigma
        name = isempty(d.label) ? "dataset_$(i)" : d.label
        push!(per_dataset, name => Report(sum(abs2, pulls), n_points(d), res, pulls, Pair{String, Report}[]))
        append!(all_res, res)
        append!(all_pulls, pulls)
    end
    return Report(sum(abs2, all_pulls), dof(p), all_res, all_pulls, per_dataset)
end

"""
    fold_diagnostics(p::Problem, x=p.x0) -> Vector{FoldDiagnostics}

Return the self-check of each analytic fold group of `p` at `x`. The vector is
empty if no group uses the analytic fold.
"""
function fold_diagnostics(p::Problem, x::AbstractVector{<:Real} = p.x0)
    params = params_at(p, Vector{Float64}(x))
    return FoldDiagnostics[
        fold_diagnostics(p.spec, params, g.fold; exit_pair_index = g.exit_pair)
            for g in p.groups if g.fold isa AnalyticFold
    ]
end

"""
    boundary_conditions(p::Problem) -> BoundaryConditions

Return the boundary condition of each `(J^pi, channel label)` that the model uses.
"""
function boundary_conditions(p::Problem)
    out = BoundaryConditions()
    for (sector, s) in zip(reaction_sectors(p.reaction), p.spec.sectors)
        jpi = format_jpi(sector.jpi)
        for (ch, b) in zip(sector.channels, s.boundary_conditions)
            out[(jpi, ch.label)] = b
        end
    end
    return out
end

"""
    reaction_at(p::Problem, x=p.x0; parameters=:observed) -> Reaction

Return the reaction with the free parameters `x`, with observed (Brune) parameters
(default) or formal ones (`parameters=:formal`). The reaction stores the boundary
conditions of `p`, so a new `Problem` from it uses the same formal energies.

Widths become `Amplitude`. A change of form keeps `kind` and `fixed` of each level,
gives each level an amplitude in each channel of its `J^pi`, and drops
`energy_range` and `width_max`, which bound the other form.
"""
function reaction_at(p::Problem, x::AbstractVector{<:Real} = p.x0; parameters::Symbol = :observed)
    parameters in _PARAMETER_FORMS || throw(ArgumentError("parameters must be one of $(_PARAMETER_FORMS)"))
    rxn = _with_params(p.reaction, params_at(p, Vector{Float64}(x)), boundary_conditions(p))
    return parameters === :observed ? to_observed(rxn) : to_formal(rxn)
end

# `rxn` with the energies, amplitudes and background matrices of `params` (in the
# form of `rxn`). Widths become `Amplitude`.
function _with_params(rxn::Reaction, params::Params{Float64}, bcs::BoundaryConditions)
    sectors = reaction_sectors(rxn)
    length(sectors) == length(params.sectors) ||
        throw(ArgumentError("params does not match the compiled structure of the reaction"))
    by_jpi = Dict(s.jpi => (s, sp) for (s, sp) in zip(sectors, params.sectors))
    seen = Dict{SpinParity, Int}()
    levels = Level[]
    for lvl in rxn.levels
        jpi = spin_parity(lvl)
        k = seen[jpi] = get(seen, jpi, 0) + 1
        sector, sp = by_jpi[jpi]
        widths = Dict{String, Width}(
            ch.label => Amplitude(sp.gammas[c, k]) for (c, ch) in enumerate(sector.channels) if haskey(lvl.widths, ch.label)
        )
        energy = sp.energies_mev[k]
        if lvl.energy_range !== nothing
            # A fit ends inside the range. Rounding must not reject it.
            energy = clamp(energy, lvl.energy_range...)
        end
        push!(
            levels,
            Level(
                lvl.jpi, energy, widths;
                fixed = lvl.fixed, kind = lvl.kind, energy_range = lvl.energy_range, width_max = lvl.width_max,
            ),
        )
    end
    backgrounds = Background[]
    for bg in rxn.backgrounds
        sector, sp = by_jpi[spin_parity(bg)]
        n_ch = length(sector.channels)
        pos = Dict(ch.label => i for (i, ch) in enumerate(sector.channels))
        idx = [pos[l] for l in bg.channels]
        r0_full = _unpack_r0_generic(sp.r0_triu, n_ch)
        r0 = r0_full[idx, idx]
        r0 = 0.5 .* (r0 .+ transpose(r0))
        bg.r0_max === nothing || (r0 = clamp.(r0, .-bg.r0_max, bg.r0_max))
        r1 = nothing
        if bg.r1 !== nothing
            r1 = max.(sp.r1_diag[idx], 0.0)
            bg.r1_max === nothing || (r1 = min.(r1, bg.r1_max))
        end
        push!(
            backgrounds,
            Background(
                bg.jpi, bg.channels, r0;
                r1 = r1,
                reference_energy_mev = bg.reference_energy_mev,
                fixed = bg.fixed,
                r0_max = bg.r0_max,
                r1_max = bg.r1_max,
                min_width_mev = bg.min_width_mev,
            ),
        )
    end
    return Reaction(
        rxn.channel_radius_fm,
        rxn.separation_energy_mev;
        channels = rxn.channels,
        levels = levels,
        boundary_conditions = bcs,
        parameters = rxn.parameters,
        backgrounds = backgrounds,
    )
end

# --------------------------------------------------------------------------
# Penalised fit objective
# --------------------------------------------------------------------------

# Whether Brune's matrix N depends on a free parameter. A sector with zero or one
# level has N = [1]. Only an observed sector with at least two levels and a free
# level energy, level amplitude or R1 slope can change N.
function _has_variable_brune_edge(spec::ProblemSpec)
    for s in spec.sectors
        (s.observed && length(s.free_energies) >= 2) || continue
        (any(s.free_energies) || any(s.free_amplitudes) || any(s.free_r1_diag)) && return true
    end
    return false
end

"""
    _objective(p, params; brune_weight, smoothness_weight) -> (value, valid)

Return the fit objective `chi2 - brune_weight * brune_log_det + smoothness penalty`
at `params` and whether `params` is in the valid domain. The domain is not valid
when Brune's matrix `N` is not positive definite or the smoothness grid reaches its
wall. Skip the Brune term when `N` does not depend on a free parameter.
"""
function _objective(p::Problem, params::Params{T}; brune_weight::Real, smoothness_weight::Real) where {T}
    value = _chi2_params(p, params)
    valid = true
    if brune_weight != 0 && _has_variable_brune_edge(p.spec)
        ld = brune_log_det(p.spec, params)
        isfinite(_primal_float(ld)) || (valid = false)
        value -= brune_weight * ld
    end
    if !isempty(p.smoothness_specs)
        pen, ok = background_smoothness_penalty(p.spec, params, p.smoothness_specs, p.smoothness_arrays, smoothness_weight)
        valid &= ok
        value += pen
    end
    return value, valid
end
