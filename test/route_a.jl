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
