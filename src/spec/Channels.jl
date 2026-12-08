# Setup-time particle-channel metadata and nonrelativistic kinematics.

"""
    ParticleSpec(label, charge_number, mass_mev_c2, twice_spin, parity)

Immutable setup-time specification for a particle.
"""
struct ParticleSpec
    label::String
    charge_number::Int
    mass_mev_c2::Float64
    twice_spin::Int
    parity::Parity

    function ParticleSpec(
            label::AbstractString,
            charge_number::Integer,
            mass_mev_c2::Real,
            twice_spin::Integer,
            parity::Parity,
        )
        lbl = String(label)
        if isempty(strip(lbl))
            throw(ArgumentError("label must not be empty"))
        end
        if charge_number isa Bool
            throw(TypeError(:ParticleSpec, "charge_number", Integer, charge_number))
        end
        z = Int(charge_number)
        if z < 0
            throw(ArgumentError("charge_number must be non-negative"))
        end
        if mass_mev_c2 isa Bool
            throw(TypeError(:ParticleSpec, "mass_mev_c2", Real, mass_mev_c2))
        end
        m = Float64(mass_mev_c2)
        if !isfinite(m) || m <= 0.0
            throw(ArgumentError("mass_mev_c2 must be finite and positive"))
        end
        ts = _validate_twice_angular_momentum("twice_spin", twice_spin)
        return new(lbl, z, m, ts, parity)
    end
end

"""
    ParticlePairSpec(projectile, target, threshold_mev)

Ordered projectile-target pair with a threshold energy in MeV.
"""
struct ParticlePairSpec
    projectile::ParticleSpec
    target::ParticleSpec
    threshold_mev::Float64

    function ParticlePairSpec(
            projectile::ParticleSpec, target::ParticleSpec, threshold_mev::Real
        )
        if threshold_mev isa Bool
            throw(TypeError(:ParticlePairSpec, "threshold_mev", Real, threshold_mev))
        end
        thr = Float64(threshold_mev)
        if !isfinite(thr)
            throw(ArgumentError("threshold_mev must be finite"))
        end
        return new(projectile, target, thr)
    end
end

"""
    reduced_mass_mev_c2(pair::ParticlePairSpec) -> Float64

Nonrelativistic reduced mass expressed as a mass-energy in MeV.
"""
function reduced_mass_mev_c2(pair::ParticlePairSpec)
    mp = pair.projectile.mass_mev_c2
    mt = pair.target.mass_mev_c2
    return mp * mt / (mp + mt)
end

"""
    ChannelSpec(pair, twice_channel_spin, ell, sector)

Particle pair coupled to one `(s, ell, J^pi)` channel.
"""
struct ChannelSpec
    pair::ParticlePairSpec
    twice_channel_spin::Int
    ell::Int
    sector::SpinParity

    function ChannelSpec(
            pair::ParticlePairSpec,
            twice_channel_spin::Integer,
            ell::Integer,
            sector::SpinParity,
        )
        ts = _validate_twice_angular_momentum("twice_channel_spin", twice_channel_spin)
        l = _validate_ell(ell)
        if !is_allowed_channel(
                pair.projectile.twice_spin,
                pair.target.twice_spin,
                pair.projectile.parity,
                pair.target.parity,
                ts,
                l,
                sector,
            )
            throw(ArgumentError("channel spin, orbital momentum, parity, and sector disagree"))
        end
        return new(pair, ts, l, sector)
    end
end

"""
    ChannelClassification

Boolean masks that classify energies relative to a channel threshold.
"""
struct ChannelClassification
    open::BitVector
    closed::BitVector
    threshold::BitVector
end

"""
    OpenChannelCoordinates

Dimensionless Coulomb coordinates for energies above threshold.
"""
struct OpenChannelCoordinates
    relative_energy_mev::Vector{Float64}
    k_fm_inverse::Vector{Float64}
    eta::Vector{Float64}
    rho::Matrix{Float64}
end

"""
    ClosedChannelCoordinates

Whittaker coordinates for energies below threshold.
"""
struct ClosedChannelCoordinates
    energy_gap_mev::Vector{Float64}
    kappa_fm_inverse::Vector{Float64}
    eta::Vector{Float64}
    kappa_a::Matrix{Float64}
end

function _one_dimensional_finite_array(name::AbstractString, values::AbstractVector)
    arr = Float64.(collect(values))
    if isempty(arr)
        throw(ArgumentError("$(name) must not be empty"))
    end
    if !all(isfinite, arr)
        throw(ArgumentError("$(name) must contain only finite values"))
    end
    return arr
end

function _one_dimensional_finite_array(name::AbstractString, values::AbstractArray)
    if ndims(values) != 1
        throw(ArgumentError("$(name) must be one-dimensional"))
    end
    return _one_dimensional_finite_array(name, vec(values))
end

function _positive_radii(radii_fm::AbstractArray)
    radii = _one_dimensional_finite_array("radii_fm", radii_fm)
    if any(r -> r <= 0.0, radii)
        throw(ArgumentError("radii_fm must be strictly positive"))
    end
    return radii
end

"""
    classify_channel_energies(pair::ParticlePairSpec, energies_mev) -> ChannelClassification

Classify energies as open, closed, or exact threshold relative to `pair.threshold_mev`.
"""
function classify_channel_energies(pair::ParticlePairSpec, energies_mev::AbstractArray)
    energies = _one_dimensional_finite_array("energies_mev", energies_mev)
    return ChannelClassification(
        energies .> pair.threshold_mev,
        energies .< pair.threshold_mev,
        energies .== pair.threshold_mev,
    )
end

function _wave_number_fm_inverse(reduced_mass::Float64, energy_mev::Vector{Float64})
    return sqrt.(2.0 .* reduced_mass .* energy_mev) ./ HBAR_C_MEV_FM
end

function _sommerfeld_parameter(pair::ParticlePairSpec, wave_number::Vector{Float64})
    z_prod = pair.projectile.charge_number * pair.target.charge_number
    if z_prod == 0
        return zeros(Float64, length(wave_number))
    end
    scale = FINE_STRUCTURE_CONSTANT * z_prod * reduced_mass_mev_c2(pair) / HBAR_C_MEV_FM
    return scale ./ wave_number
end

"""
    open_channel_coordinates(pair::ParticlePairSpec, energies_mev, radii_fm) -> OpenChannelCoordinates

Map strictly above-threshold energies and radii to `(k, eta, rho)`.
"""
function open_channel_coordinates(
        pair::ParticlePairSpec, energies_mev::AbstractArray, radii_fm::AbstractArray
    )
    cls = classify_channel_energies(pair, energies_mev)
    if !all(cls.open)
        throw(ArgumentError("open-channel energies must be strictly above threshold"))
    end
    energies = _one_dimensional_finite_array("energies_mev", energies_mev)
    radii = _positive_radii(radii_fm)
    rel_e = energies .- pair.threshold_mev
    k = _wave_number_fm_inverse(reduced_mass_mev_c2(pair), rel_e)
    eta = _sommerfeld_parameter(pair, k)
    rho = k * transpose(radii)
    return OpenChannelCoordinates(rel_e, k, eta, rho)
end

"""
    closed_channel_coordinates(pair::ParticlePairSpec, energies_mev, radii_fm) -> ClosedChannelCoordinates

Map strictly below-threshold energies and radii to `(kappa, eta, kappa * a)`.
"""
function closed_channel_coordinates(
        pair::ParticlePairSpec, energies_mev::AbstractArray, radii_fm::AbstractArray
    )
    cls = classify_channel_energies(pair, energies_mev)
    if !all(cls.closed)
        throw(ArgumentError("closed-channel energies must be strictly below threshold"))
    end
    energies = _one_dimensional_finite_array("energies_mev", energies_mev)
    radii = _positive_radii(radii_fm)
    gap = pair.threshold_mev .- energies
    kappa = _wave_number_fm_inverse(reduced_mass_mev_c2(pair), gap)
    eta = _sommerfeld_parameter(pair, kappa)
    kappa_a = kappa * transpose(radii)
    return ClosedChannelCoordinates(gap, kappa, eta, kappa_a)
end
