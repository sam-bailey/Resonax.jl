# Route A test oracle: direct coherent sum of Lane & Thomas amplitudes
# over spin projections with Clebsch-Gordan coefficients and spherical harmonics.

using Resonax

# Condon-Shortley real spherical harmonic Y_l^m(theta, 0) in pure Julia.
function spherical_harmonic_phi0(ell::Int, m::Int, theta::Float64)
    abs_m = abs(m)
    abs_m > ell && return 0.0
    x = cos(theta)
    s = sin(theta)

    pmm = 1.0 / sqrt(4.0 * pi)
    for k in 1:abs_m
        pmm = -sqrt((2 * k + 1) / (2.0 * k)) * s * pmm
    end
    val = if ell == abs_m
        pmm
    else
        pm1m = sqrt(2.0 * abs_m + 3.0) * x * pmm
        if ell == abs_m + 1
            pm1m
        else
            p_prev2 = pmm
            p_prev1 = pm1m
            p_curr = 0.0
            for l in (abs_m + 2):ell
                a = sqrt((4.0 * l * l - 1.0) / (l * l - abs_m * abs_m))
                b = sqrt(((l - 1.0)^2 - abs_m * abs_m) / (4.0 * (l - 1.0)^2 - 1.0))
                p_curr = a * (x * p_prev1 - b * p_prev2)
                p_prev2 = p_prev1
                p_prev1 = p_curr
            end
            p_curr
        end
    end
    return m < 0 && isodd(abs_m) ? -val : val
end

function legendre_p(l::Int, x::Float64)
    l == 0 && return 1.0
    l == 1 && return x
    p0 = 1.0
    p1 = x
    for k in 2:l
        p2 = ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
        p0 = p1
        p1 = p2
    end
    return p1
end

struct ChannelSpinTransition
    sector::SpinParity
    twice_channel_spin_in::Int
    ell_in::Int
    twice_channel_spin_out::Int
    ell_out::Int
end

function enumerate_allowed_transitions(
        pair_in::ParticlePairSpec,
        pair_out::ParticlePairSpec,
        sectors::AbstractVector{SpinParity};
        max_ell::Int = 10,
    )
    p_in, t_in = pair_in.projectile, pair_in.target
    p_out, t_out = pair_out.projectile, pair_out.target
    allowed_s_in = coupled_twice_j(p_in.twice_spin, t_in.twice_spin)
    allowed_s_out = coupled_twice_j(p_out.twice_spin, t_out.twice_spin)

    transitions = ChannelSpinTransition[]
    for sector in sectors
        in_chs = Tuple{Int, Int}[]
        for s_in in allowed_s_in, l_in in 0:max_ell
            if is_allowed_channel(
                    p_in.twice_spin, t_in.twice_spin, p_in.parity, t_in.parity, s_in, l_in, sector
                )
                push!(in_chs, (s_in, l_in))
            end
        end
        out_chs = Tuple{Int, Int}[]
        for s_out in allowed_s_out, l_out in 0:max_ell
            if is_allowed_channel(
                    p_out.twice_spin, t_out.twice_spin, p_out.parity, t_out.parity, s_out, l_out, sector
                )
                push!(out_chs, (s_out, l_out))
            end
        end
        for (s_in, l_in) in in_chs, (s_out, l_out) in out_chs
            push!(transitions, ChannelSpinTransition(sector, s_in, l_in, s_out, l_out))
        end
    end
    return transitions
end

struct RouteAGeometricCoefficient
    transition_index::Int
    twice_m_s_in::Int
    twice_m_s_out::Int
    m_ell_out::Int
    real_factor::Float64
    imag_factor::Float64
end

struct RouteBLegendreCoefficient
    l_rank::Int
    transition_index_1::Int
    transition_index_2::Int
    coefficient::Float64
end

struct AngularCouplingTable
    pair_in::ParticlePairSpec
    pair_out::ParticlePairSpec
    transitions::Vector{ChannelSpinTransition}
    route_a_coefficients::Vector{RouteAGeometricCoefficient}
    route_b_coefficients::Vector{RouteBLegendreCoefficient}
    max_l_rank::Int
end

function build_angular_coupling_table(
        pair_in::ParticlePairSpec,
        pair_out::ParticlePairSpec,
        sectors::AbstractVector{SpinParity};
        max_ell::Int = 10,
    )
    transitions = enumerate_allowed_transitions(pair_in, pair_out, sectors; max_ell = max_ell)
    route_a = RouteAGeometricCoefficient[]
    for (idx, tr) in enumerate(transitions)
        s_in = tr.twice_channel_spin_in
        s_out = tr.twice_channel_spin_out
        l_in = tr.ell_in
        l_out = tr.ell_out
        tj = tr.sector.twice_j

        # Lane & Thomas (1958) Eq. (VIII, 2.2) absorbs i^(l - l') into the collision basis.
        knorm = sqrt(pi * (2 * l_in + 1))

        for t_ms in (-s_in):2:s_in
            abs(t_ms) > tj && continue
            cg_in = clebsch_gordan_exact(s_in, 2 * l_in, tj, t_ms, 0, t_ms)
            cg_in == 0.0 && continue
            for t_msp in (-s_out):2:s_out
                t_mlp = t_ms - t_msp
                mlp = t_mlp ÷ 2
                abs(mlp) > l_out && continue
                cg_out = clebsch_gordan_exact(s_out, 2 * l_out, tj, t_msp, t_mlp, t_ms)
                cg_out == 0.0 && continue
                mag = knorm * cg_in * cg_out
                push!(
                    route_a,
                    RouteAGeometricCoefficient(
                        idx, t_ms, t_msp, mlp, mag, 0.0
                    ),
                )
            end
        end
    end

    max_l = isempty(transitions) ? 0 : maximum(tr.ell_in + tr.ell_out for tr in transitions)
    route_b = RouteBLegendreCoefficient[]
    for l_rank in 0:max_l
        for (i1, t1) in enumerate(transitions), (i2, t2) in enumerate(transitions)
            t1.twice_channel_spin_in == t2.twice_channel_spin_in || continue
            t1.twice_channel_spin_out == t2.twice_channel_spin_out || continue
            s_in = t1.twice_channel_spin_in
            s_out = t1.twice_channel_spin_out
            z_in = huby_z_bar_exact(t1.ell_in, t1.sector.twice_j, t2.ell_in, t2.sector.twice_j, s_in, l_rank)
            z_in == 0.0 && continue
            z_out = huby_z_bar_exact(t1.ell_out, t1.sector.twice_j, t2.ell_out, t2.sector.twice_j, s_out, l_rank)
            z_out == 0.0 && continue
            spin_phase = iseven((s_in - s_out) ÷ 2) ? 1.0 : -1.0
            push!(route_b, RouteBLegendreCoefficient(l_rank, i1, i2, 0.25 * spin_phase * z_in * z_out))
        end
    end

    return AngularCouplingTable(pair_in, pair_out, transitions, route_a, route_b, max_l)
end

"""Route A coupling tensor of shape (n_angles, n_projections, n_transitions)."""
struct RouteACouplingTensor
    tensor::Array{ComplexF64, 3}
    is_diagonal_projection::Vector{Bool}
    projections::Vector{NTuple{4, Int}}
    ell_in::Vector{Int}
    ell_out::Vector{Int}
    thetas::Vector{Float64}
end

function build_route_a_coupling_tensor(table::AngularCouplingTable, thetas::AbstractVector{<:Real})
    isempty(thetas) && throw(ArgumentError("thetas must not be empty"))
    proj_of(c) = let tr = table.transitions[c.transition_index]
        (tr.twice_channel_spin_in, c.twice_m_s_in, tr.twice_channel_spin_out, c.twice_m_s_out)
    end
    projections = sort!(unique(proj_of(c) for c in table.route_a_coefficients))
    proj_idx = Dict(k => i for (i, k) in enumerate(projections))
    th = Float64.(collect(thetas))
    tensor = zeros(ComplexF64, length(th), length(projections), length(table.transitions))
    for c in table.route_a_coefficients
        p = proj_idx[proj_of(c)]
        l_out = table.transitions[c.transition_index].ell_out
        factor = complex(c.real_factor, c.imag_factor)
        for (m, t) in enumerate(th)
            tensor[m, p, c.transition_index] += factor * spherical_harmonic_phi0(l_out, c.m_ell_out, t)
        end
    end
    is_diag = Bool[k[1] == k[3] && k[2] == k[4] for k in projections]
    ell_in = Int[tr.ell_in for tr in table.transitions]
    ell_out = Int[tr.ell_out for tr in table.transitions]
    return RouteACouplingTensor(tensor, is_diag, projections, ell_in, ell_out, th)
end

"""Rutherford amplitude (Lane and Thomas Eq. VIII 2.1, global sigma_0 factored out). Zero if eta = 0."""
function coulomb_scattering_amplitude(k::Real, eta::Real, thetas::AbstractVector{<:Real})
    eta > 0 || return zeros(ComplexF64, length(thetas))
    return ComplexF64[
        let s2 = max(sin(t / 2)^2, 1.0e-30)
            -(eta / (2k * s2)) * cis(-eta * log(s2))
        end for t in thetas
    ]
end

"""Coulomb phase shift omega_l = sigma_l - sigma_0 = sum_{n=1}^{l} atan(eta / n)."""
coulomb_phase_omega(ell::Int, eta::Real) = sum((atan(eta / n) for n in 1:ell); init = 0.0)

"""
Nuclear amplitudes of shape (n_angles, n_projections) for elastic transitions.
With Coulomb (eta > 0), T = exp(i (omega_l + omega_l')) (1 - U) (Lane and Thomas Eq. VIII 2.2).
"""
function nuclear_scattering_amplitude(tens::RouteACouplingTensor, u::AbstractVector{<:Complex}, k_in::Real; eta::Real = 0.0)
    t_matrix = ComplexF64[
        cis(coulomb_phase_omega(tens.ell_in[t], eta) + coulomb_phase_omega(tens.ell_out[t], eta)) * (1 - u[t])
            for t in eachindex(u)
    ]
    n_ang, n_proj, n_tr = size(tens.tensor)
    out = zeros(ComplexF64, n_ang, n_proj)
    for t in 1:n_tr, p in 1:n_proj, m in 1:n_ang
        out[m, p] += tens.tensor[m, p, t] * t_matrix[t]
    end
    return (im / k_in) .* out
end

"""Add the Rutherford amplitude to the diagonal spin projections."""
function total_scattering_amplitude(f_nuc::AbstractMatrix, f_coul::AbstractVector, is_diag::AbstractVector{Bool})
    out = copy(f_nuc)
    for p in eachindex(is_diag)
        is_diag[p] && (out[:, p] .+= f_coul)
    end
    return out
end

"""Unpolarized dsigma/dOmega from total amplitudes (n_angles, n_projections)."""
function differential_cross_section(f_tot::AbstractMatrix, twice_spin_proj::Int, twice_spin_target::Int; unit::Symbol = :barn)
    scale = unit === :fm2 ? 1.0 : unit === :barn ? 0.01 : unit === :millibarn ? 10.0 :
        throw(ArgumentError("unknown unit $(unit)"))
    g = 1.0 / ((twice_spin_proj + 1) * (twice_spin_target + 1))
    return vec(g .* sum(abs2, f_tot; dims = 2)) .* scale
end
