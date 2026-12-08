# Complex-symmetric, open-channel-unitary R-matrix collision matrix U.

function _validate_collision_inputs(
        level_energies_mev::AbstractVector,
        reduced_width_amplitudes::AbstractMatrix,
        penetrabilities::AbstractVector,
        shift_functions::AbstractVector,
        boundary_conditions::AbstractVector,
        cos_phi::Union{Nothing, AbstractVector},
        sin_phi::Union{Nothing, AbstractVector},
    )
    n_ch, n_lvl = size(reduced_width_amplitudes)
    n_ch > 0 || throw(ArgumentError("sector must contain at least one channel"))
    length(level_energies_mev) == n_lvl ||
        throw(ArgumentError("level energies and reduced-width level axis disagree"))
    length(penetrabilities) == n_ch ||
        throw(ArgumentError("penetrabilities and reduced-width channel axis disagree"))
    length(shift_functions) == n_ch ||
        throw(ArgumentError("shift functions and reduced-width channel axis disagree"))
    length(boundary_conditions) == n_ch ||
        throw(ArgumentError("boundary conditions and reduced-width channel axis disagree"))
    if (cos_phi === nothing) != (sin_phi === nothing)
        throw(ArgumentError("cos_phi and sin_phi must either both be provided or both be nothing"))
    end
    if cos_phi !== nothing && length(cos_phi) != n_ch
        throw(ArgumentError("cos_phi must have length n_channels"))
    end
    return if sin_phi !== nothing && length(sin_phi) != n_ch
        throw(ArgumentError("sin_phi must have length n_channels"))
    end
end

function _assemble_collision_from_response(
        response_x::AbstractMatrix{CX},
        penetrabilities::AbstractVector,
        cos_phi::Union{Nothing, AbstractVector},
        sin_phi::Union{Nothing, AbstractVector},
    ) where {CX <: Number}
    n_ch = size(response_x, 1)
    p_sqrt = [_primal_float(real(p)) > 0.0 ? sqrt(float(p)) : zero(float(p)) for p in penetrabilities]
    u = Matrix{CX}(undef, n_ch, n_ch)
    @inbounds for j in 1:n_ch, i in 1:n_ch
        w_ij = (i == j ? one(CX) : zero(CX)) + 2im * p_sqrt[i] * response_x[i, j] * p_sqrt[j]
        u[i, j] = w_ij
    end
    if cos_phi !== nothing && sin_phi !== nothing
        @inbounds for j in 1:n_ch, i in 1:n_ch
            omega_i = cos_phi[i] - im * sin_phi[i]
            omega_j = cos_phi[j] - im * sin_phi[j]
            u[i, j] *= omega_i * omega_j
        end
    end
    return u
end

"""
    collision_matrix(level_energies_mev, reduced_width_amplitudes, penetrabilities, shift_functions, boundary_conditions, energy_mev; cos_phi=nothing, sin_phi=nothing, r_bg=nothing)

Construct the complex-symmetric collision matrix `U = Omega (I + 2 i P^(1/2) X P^(1/2)) Omega`.
"""
function collision_matrix(
        level_energies_mev::AbstractVector,
        reduced_width_amplitudes::AbstractMatrix,
        penetrabilities::AbstractVector,
        shift_functions::AbstractVector,
        boundary_conditions::AbstractVector,
        energy_mev::Number,
        cos_phi::Union{Nothing, AbstractVector},
        sin_phi::Union{Nothing, AbstractVector},
        r_bg::Union{Nothing, AbstractMatrix},
    )
    _validate_collision_inputs(
        level_energies_mev,
        reduced_width_amplitudes,
        penetrabilities,
        shift_functions,
        boundary_conditions,
        cos_phi,
        sin_phi,
    )
    l_minus_b = (shift_functions .- boundary_conditions) .+ im .* penetrabilities
    response_x = reduced_rmatrix_response(
        level_energies_mev, reduced_width_amplitudes, l_minus_b, energy_mev; r_bg = r_bg
    )
    return _assemble_collision_from_response(response_x, penetrabilities, cos_phi, sin_phi)
end

collision_matrix(
    level_energies_mev::AbstractVector,
    reduced_width_amplitudes::AbstractMatrix,
    penetrabilities::AbstractVector,
    shift_functions::AbstractVector,
    boundary_conditions::AbstractVector,
    energy_mev::Number;
    cos_phi::Union{Nothing, AbstractVector} = nothing,
    sin_phi::Union{Nothing, AbstractVector} = nothing,
    r_bg::Union{Nothing, AbstractMatrix} = nothing,
) = collision_matrix(
    level_energies_mev,
    reduced_width_amplitudes,
    penetrabilities,
    shift_functions,
    boundary_conditions,
    energy_mev,
    cos_phi,
    sin_phi,
    r_bg,
)

function collision_matrix_observed(
        state::BruneSectorState,
        penetrabilities::AbstractVector,
        shift_functions::AbstractVector,
        boundary_conditions::AbstractVector,
        energy_ex::Number;
        cos_phi::Union{Nothing, AbstractVector} = nothing,
        sin_phi::Union{Nothing, AbstractVector} = nothing,
        r_bg::Union{Nothing, AbstractMatrix} = nothing,
    )
    l_minus_b = (shift_functions .- boundary_conditions) .+ im .* penetrabilities
    response_x = brune_rmatrix_response(
        state.m_mat,
        state.n_mat,
        state.g_eff,
        l_minus_b,
        energy_ex;
        r_bg = r_bg,
        decoupled = state.decoupled,
    )
    return _assemble_collision_from_response(response_x, penetrabilities, cos_phi, sin_phi)
end
