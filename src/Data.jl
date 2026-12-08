# Measured data and experimental resolution descriptions.

"""Supported differential cross-section units per steradian."""
const UNITS = (:barn, :millibarn, :fm2)

function _normalize_res_field(value, name::AbstractString; allow_nothing::Bool = true)
    if value === nothing
        allow_nothing || throw(ArgumentError("$(name) must not be nothing"))
        return nothing
    elseif value isa Real && !(value isa Bool)
        v = Float64(value)
        return v
    elseif value isa AbstractArray
        if ndims(value) == 0
            return Float64(value[])
        elseif ndims(value) == 1
            return Float64.(collect(value))
        else
            throw(ArgumentError("$(name) must be a scalar or 1-D vector"))
        end
    else
        throw(TypeError(:Resolution, name, Union{Real, AbstractVector}, value))
    end
end

function _broadcast_1d(value::Union{Real, AbstractVector}, n::Int, name::AbstractString)
    if value isa Real
        return fill(Float64(value), n)
    elseif length(value) == 1
        return fill(Float64(value[1]), n)
    elseif length(value) == n
        return Float64.(collect(value))
    else
        throw(ArgumentError("$(name) length $(length(value)) does not match $(n) points"))
    end
end

"""
    Resolution(; energy_sigma_mev=0.0, angle_half_width_deg=nothing, angle_sigma_deg=nothing, correlation=0.0)

Experimental resolution of a measurement (scalar or one value per point).

- `energy_sigma_mev`: Gaussian standard deviation in centre-of-mass energy (MeV).
- `angle_half_width_deg`: detector acceptance half width in centre-of-mass angle (deg).
- `angle_sigma_deg` and `correlation`: correlated 2-D Gaussian kernel in energy and angle.
"""
struct Resolution
    energy_sigma_mev::Union{Float64, Vector{Float64}}
    angle_half_width_deg::Union{Nothing, Float64, Vector{Float64}}
    angle_sigma_deg::Union{Nothing, Float64, Vector{Float64}}
    correlation::Union{Float64, Vector{Float64}}

    function Resolution(;
            energy_sigma_mev = 0.0,
            angle_half_width_deg = nothing,
            angle_sigma_deg = nothing,
            correlation = 0.0,
        )
        e_sig = _normalize_res_field(energy_sigma_mev, "energy_sigma_mev"; allow_nothing = false)
        a_hw = _normalize_res_field(angle_half_width_deg, "angle_half_width_deg")
        a_sig = _normalize_res_field(angle_sigma_deg, "angle_sigma_deg")
        corr = _normalize_res_field(correlation, "correlation"; allow_nothing = false)

        for (name, val) in (
                ("energy_sigma_mev", e_sig),
                ("angle_half_width_deg", a_hw),
                ("angle_sigma_deg", a_sig),
            )
            if val !== nothing && any(x -> x < 0.0, val)
                throw(ArgumentError("$(name) must be non-negative"))
            end
        end
        if any(x -> x < -1.0 || x > 1.0, corr)
            throw(ArgumentError("correlation must be in [-1, 1]"))
        end
        if a_sig === nothing && any(!=(0.0), corr)
            throw(ArgumentError("correlation needs angle_sigma_deg"))
        end
        return new(e_sig, a_hw, a_sig, corr)
    end
end

function Resolution(
        energy_sigma_mev,
        angle_half_width_deg = nothing,
        angle_sigma_deg = nothing,
        correlation = 0.0,
    )
    return Resolution(;
        energy_sigma_mev = energy_sigma_mev,
        angle_half_width_deg = angle_half_width_deg,
        angle_sigma_deg = angle_sigma_deg,
        correlation = correlation,
    )
end

Base.:(==)(a::Resolution, b::Resolution) =
    a.energy_sigma_mev == b.energy_sigma_mev &&
    a.angle_half_width_deg == b.angle_half_width_deg &&
    a.angle_sigma_deg == b.angle_sigma_deg &&
    a.correlation == b.correlation

function Base.hash(r::Resolution, h::UInt)
    return hash(
        (
            r.energy_sigma_mev,
            r.angle_half_width_deg,
            r.angle_sigma_deg,
            r.correlation,
        ), h
    )
end

"""
    is_correlated_kernel(r::Resolution) -> Bool

Return `true` when `r` defines a correlated 2-D `(E, theta)` kernel.
"""
is_correlated_kernel(r::Resolution) = r.angle_sigma_deg !== nothing

"""
    per_point(r::Resolution, n::Int) -> NamedTuple

Broadcast each field of `r` to `n` points (`nothing` stays `nothing`).
"""
function per_point(r::Resolution, n::Int)
    return (
        energy_sigma_mev = _broadcast_1d(r.energy_sigma_mev, n, "energy_sigma_mev"),
        angle_half_width_deg = (
            r.angle_half_width_deg === nothing ? nothing :
                _broadcast_1d(r.angle_half_width_deg, n, "angle_half_width_deg")
        ),
        angle_sigma_deg = (
            r.angle_sigma_deg === nothing ? nothing :
                _broadcast_1d(r.angle_sigma_deg, n, "angle_sigma_deg")
        ),
        correlation = _broadcast_1d(r.correlation, n, "correlation"),
    )
end

function to_dict(r::Resolution)
    plain(v) = v === nothing ? nothing : (v isa Vector ? copy(v) : Float64(v))
    return Dict{String, Any}(
        "energy_sigma_mev" => plain(r.energy_sigma_mev),
        "angle_half_width_deg" => plain(r.angle_half_width_deg),
        "angle_sigma_deg" => plain(r.angle_sigma_deg),
        "correlation" => plain(r.correlation),
    )
end

function resolution_from_dict(data::AbstractDict)
    return Resolution(;
        energy_sigma_mev = get(data, "energy_sigma_mev", 0.0),
        angle_half_width_deg = get(data, "angle_half_width_deg", nothing),
        angle_sigma_deg = get(data, "angle_sigma_deg", nothing),
        correlation = get(data, "correlation", 0.0),
    )
end

function _broadcast_e_theta(energies_in, theta_in)
    e_vec = energies_in isa Real ? [Float64(energies_in)] : Float64.(collect(energies_in))
    t_vec = theta_in isa Real ? [Float64(theta_in)] : Float64.(collect(theta_in))
    if isempty(e_vec) || isempty(t_vec)
        throw(ArgumentError("energies_mev and theta_deg must give one non-empty 1-D shape"))
    end
    n = max(length(e_vec), length(t_vec))
    if (length(e_vec) != 1 && length(e_vec) != n) || (length(t_vec) != 1 && length(t_vec) != n)
        throw(ArgumentError("energies_mev and theta_deg shapes $(length(e_vec)) and $(length(t_vec)) cannot broadcast"))
    end
    e_out = length(e_vec) == 1 ? fill(e_vec[1], n) : e_vec
    t_out = length(t_vec) == 1 ? fill(t_vec[1], n) : t_vec
    return e_out, t_out
end

"""
    Dataset(energies_mev, theta_deg; values=nothing, sigma=nothing, resolution=nothing, unit=:barn, exit_pair=1, label="")

Points in centre-of-mass energy (MeV, entrance pair) and angle (deg), with
optional measured differential cross sections and uncertainties.
`exit_pair` is a 1-based index into `reaction_pairs(reaction)`.
"""
struct Dataset
    energies_mev::Vector{Float64}
    theta_deg::Vector{Float64}
    values::Union{Nothing, Vector{Float64}}
    sigma::Union{Nothing, Vector{Float64}}
    resolution::Union{Nothing, Resolution}
    unit::Symbol
    exit_pair::Int
    label::String

    function Dataset(
            energies_mev,
            theta_deg;
            values = nothing,
            sigma = nothing,
            resolution::Union{Nothing, Resolution} = nothing,
            unit::Union{Symbol, AbstractString} = :barn,
            exit_pair::Integer = 1,
            label::AbstractString = "",
        )
        e_vec, t_vec = _broadcast_e_theta(energies_mev, theta_deg)
        n = length(e_vec)

        if (values === nothing) != (sigma === nothing)
            throw(ArgumentError("give values and sigma together, or neither"))
        end
        vals_out = nothing
        sig_out = nothing
        if values !== nothing
            vals_out = values isa Real ? [Float64(values)] : Float64.(collect(values))
            sig_out = sigma isa Real ? [Float64(sigma)] : Float64.(collect(sigma))
            if length(vals_out) != n || length(sig_out) != n
                throw(
                    ArgumentError(
                        "values and sigma must match energies_mev length $(n); got $(length(vals_out)), $(length(sig_out))"
                    )
                )
            end
            if any(s -> s <= 0.0, sig_out)
                throw(ArgumentError("sigma must be positive everywhere"))
            end
        end
        if resolution !== nothing
            per_point(resolution, n)
        end
        unit_sym = unit isa Symbol ? unit : Symbol(unit)
        if !(unit_sym in UNITS)
            throw(ArgumentError("unit must be one of $(UNITS), got $(repr(unit))"))
        end
        if exit_pair isa Bool
            throw(TypeError(:Dataset, "exit_pair", Integer, exit_pair))
        end
        ep = Int(exit_pair)
        if ep < 1
            throw(ArgumentError("exit_pair must be a 1-based positive integer, got $(ep)"))
        end
        return new(e_vec, t_vec, vals_out, sig_out, resolution, unit_sym, ep, String(label))
    end
end

function Dataset(
        energies_mev,
        theta_deg,
        values,
        sigma,
        resolution = nothing,
        unit = :barn,
        exit_pair::Integer = 1,
        label::AbstractString = "",
    )
    return Dataset(
        energies_mev,
        theta_deg;
        values = values,
        sigma = sigma,
        resolution = resolution,
        unit = unit,
        exit_pair = exit_pair,
        label = label,
    )
end

Base.:(==)(a::Dataset, b::Dataset) =
    a.energies_mev == b.energies_mev &&
    a.theta_deg == b.theta_deg &&
    a.values == b.values &&
    a.sigma == b.sigma &&
    a.resolution == b.resolution &&
    a.unit == b.unit &&
    a.exit_pair == b.exit_pair &&
    a.label == b.label

"""Return the number of data points in `d`."""
n_points(d::Dataset) = length(d.energies_mev)

"""Return `true` when `d` contains measured values and uncertainties."""
has_values(d::Dataset) = d.values !== nothing

function to_dict(d::Dataset)
    return Dict{String, Any}(
        "energies_mev" => copy(d.energies_mev),
        "theta_deg" => copy(d.theta_deg),
        "values" => d.values === nothing ? nothing : copy(d.values),
        "sigma" => d.sigma === nothing ? nothing : copy(d.sigma),
        "resolution" => d.resolution === nothing ? nothing : to_dict(d.resolution),
        "unit" => String(d.unit),
        "exit_pair" => d.exit_pair,
        "label" => d.label,
    )
end

function dataset_from_dict(data::AbstractDict; zero_based::Bool = false)
    res_raw = get(data, "resolution", nothing)
    res = res_raw === nothing ? nothing : resolution_from_dict(res_raw)
    raw_ep = Int(get(data, "exit_pair", zero_based ? 0 : 1))
    ep = zero_based ? raw_ep + 1 : raw_ep
    return Dataset(
        data["energies_mev"],
        data["theta_deg"];
        values = get(data, "values", nothing),
        sigma = get(data, "sigma", nothing),
        resolution = res,
        unit = Symbol(get(data, "unit", "barn")),
        exit_pair = ep,
        label = get(data, "label", ""),
    )
end

function to_file(d::Union{Dataset, Any}, path::AbstractString)
    open(path, "w") do io
        JSON.print(io, to_dict(d), 2)
        write(io, "\n")
    end
    return nothing
end

function dataset_from_file(path::AbstractString; zero_based::Bool = false)
    return dataset_from_dict(JSON.parsefile(path); zero_based = zero_based)
end
