# Sector-factored first and second derivatives of the fit objective.
#
# Each data group evaluates the transition values t(e) and their analytic conjugates
# t̃(e) at a set of nodes e (real energies, or complex contour and remainder energies of
# an analytic fold). At the primal point the nodes, the Coulomb values and the fold
# geometry are fixed. Then each output is
#
#     σ_q = Re Σ_p A[q, p] E_p,   E_p = geom_p (t[nuc]ᵀ N_p t̃[nuc] + r_p - (u_p ⋅ t̃ - v_p ⋅ t) / 2i)
#
# where p runs over (node, angle column) pairs. The sector s fills only its own block of
# t and t̃, as a function of its own parameters θ_s. Thus:
#
# - first derivatives need ∂t_s/∂θ_s, one sector at a time;
# - the cross-sector Hessian blocks come from products of first derivatives;
# - second-order AD runs only inside each sector, on the scalar Re⟨T̄_s, t_s⟩ + penalties.
#
# See docs/src/design/optimizer.md.

# The free parameters of one sector (their positions in x and in the sector's own flat
# block), the sector's range of transitions, and its entrance channels. The data use
# only the transitions out of the entrance pair: `used_tr[(r - 1) * n_ch + j]` is the
# transition from channel `in_ch[r]` to channel `j`.
struct _SectorBlock
    x_index::Vector{Int}
    local_index::Vector{Int}
    tr_range::UnitRange{Int}
    n_ch::Int
    n_lvl::Int
    in_ch::Vector{Int}
    used_tr::Vector{Int}
    has_bg::Bool
    e_ref::Float64
end

function _sector_blocks(p::Problem)
    position = Dict(i => j for (j, i) in enumerate(p.free_index))
    blocks = _SectorBlock[]
    flat_offset = 0
    tr_offset = 0
    for (s, sp) in enumerate(p.params0.sectors)
        n_ch = length(p.spec.sectors[s].ells)
        len = _sector_length(sp)
        x_index = Int[]
        local_index = Int[]
        for k in 1:len
            j = get(position, flat_offset + k, 0)
            j == 0 && continue
            push!(x_index, j)
            push!(local_index, k)
        end
        tr_range = (tr_offset + 1):(tr_offset + n_ch * n_ch)
        all(k -> p.spec.transitions[k].sector_index == s, tr_range) ||
            error("transitions are not ordered by sector")
        sector_spec = p.spec.sectors[s]
        in_ch = findall(==(1), sector_spec.pair_indices)
        used_tr = Int[first(tr_range) + (i - 1) * n_ch + j - 1 for i in in_ch for j in 1:n_ch]
        for (k, tr) in enumerate(p.spec.transitions)
            if tr.sector_index == s && tr.pair_index_in == 1 && !(k in used_tr)
                error("a transition out of the entrance pair is not in an entrance row")
            end
        end
        push!(
            blocks,
            _SectorBlock(
                x_index, local_index, tr_range, n_ch, length(sp.energies_mev), in_ch, used_tr,
                sector_spec.has_background, sector_spec.background_reference_mev,
            ),
        )
        flat_offset += len
        tr_offset += n_ch * n_ch
    end
    tr_offset == length(p.spec.transitions) || error("transition count does not match the sectors")
    return blocks
end

function _sector_flat(s::SectorParams{T}) where {T}
    out = T[]
    append!(out, s.energies_mev)
    n_ch, n_lvl = size(s.gammas)
    for c in 1:n_ch, l in 1:n_lvl
        push!(out, s.gammas[c, l])
    end
    append!(out, s.r0_triu)
    append!(out, s.r1_diag)
    return out
end

# The sector `s` with the free entries `local_index` set to `θ`.
function _sector_with(s::SectorParams{Float64}, local_index::Vector{Int}, θ::AbstractVector{T}) where {T}
    FT = float(T)
    flat = Vector{FT}(_sector_flat(s))
    for (k, i) in enumerate(local_index)
        flat[i] = θ[k]
    end
    n_lvl = length(s.energies_mev)
    n_ch = size(s.gammas, 1)
    k = n_lvl
    gammas = Matrix{FT}(undef, n_ch, n_lvl)
    for c in 1:n_ch, l in 1:n_lvl
        gammas[c, l] = flat[k += 1]
    end
    r0 = flat[(k + 1):(k + length(s.r0_triu))]
    k += length(s.r0_triu)
    r1 = flat[(k + 1):(k + length(s.r1_diag))]
    return SectorParams{FT}(flat[1:n_lvl], gammas, r0, r1, s.observed)
end

# `params` with sector `s` replaced, converted to the element type of `sector`.
function _params_with_sector(params::Params{Float64}, s::Int, sector::SectorParams{T}) where {T}
    sectors = SectorParams{T}[
        i == s ? sector : SectorParams{T}(q.energies_mev, q.gammas, q.r0_triu, q.r1_diag, q.observed)
            for (i, q) in enumerate(params.sectors)
    ]
    return Params{T}(sectors)
end

# --------------------------------------------------------------------------
# Nodes: the parameter-free data at each energy where t is evaluated
# --------------------------------------------------------------------------

struct _RealNodes
    energies::Vector{Float64}
    e_x::Vector{Float64}
    coulomb::Vector{Vector{NTuple{4, Vector{Float64}}}}  # [node][pair] = (P, S, cos φ, sin φ)
    phase::Matrix{ComplexF64}                          # (n_tr, n_node)
    k_in::Vector{Float64}
    η_in::Vector{Float64}
end

function _real_nodes(spec::ProblemSpec, energies::Vector{Float64})
    s0 = spec.pairs[1].separation_energy_mev
    n_pair = length(spec.pairs)
    n_node = length(energies)
    coulomb = Vector{Vector{NTuple{4, Vector{Float64}}}}(undef, n_node)
    phase = Matrix{ComplexF64}(undef, length(spec.transitions), n_node)
    k_in = Vector{Float64}(undef, n_node)
    η_in = Vector{Float64}(undef, n_node)
    e_x = energies .+ s0
    for (n, e) in enumerate(energies)
        η_by_pair = Vector{Float64}(undef, n_pair)
        k_by_pair = Vector{Float64}(undef, n_pair)
        per_pair = Vector{NTuple{4, Vector{Float64}}}(undef, n_pair)
        for (pi, (ps, expansion)) in enumerate(zip(spec.pairs, spec.coulomb_expansions))
            μ = ps.reduced_mass_mev
            e_pair = e_x[n] - ps.separation_energy_mev
            mag = e_pair > 0.0 ? e_pair : (e_pair < 0.0 ? -e_pair : 1.0)
            k = sqrt(2.0 * μ * mag) / HBAR_C_MEV_FM
            η_by_pair[pi] = ps.charge_product == 0 ? 0.0 :
                FINE_STRUCTURE_CONSTANT * ps.charge_product * μ / (HBAR_C_MEV_FM * k)
            k_by_pair[pi] = e_pair > 0.0 ? k : sqrt(2.0 * μ) / HBAR_C_MEV_FM
            pv, sv, cv, spv = evaluate_coulomb_expansion(expansion, e_pair)
            per_pair[pi] = (Float64.(pv), Float64.(sv), Float64.(cv), Float64.(spv))
        end
        coulomb[n] = per_pair
        for (k, tr) in enumerate(spec.transitions)
            ω_in = coulomb_relative_phase(η_by_pair[tr.pair_index_in], tr.ell_in)
            ω_out = coulomb_relative_phase(η_by_pair[tr.pair_index_out], tr.ell_out)
            phase[k, n] = exp(im * (ω_in + ω_out))
        end
        k_in[n] = k_by_pair[1]
        η_in[n] = η_by_pair[1]
    end
    return _RealNodes(energies, e_x, coulomb, phase, k_in, η_in)
end

# Nodes of an analytic fold: `n_circle` complex contour nodes, then the real remainder
# nodes. A real node needs one evaluation, because there t̃ = conj(t).
struct _ComplexNodes
    n_circle::Int
    energies::Vector{ComplexF64}
    coulomb::Vector{_CoulombValues{ComplexF64}}
    shift_mirror::Vector{Matrix{ComplexF64}}
    penetrability_mirror::Vector{Matrix{ComplexF64}}
    half_widths::Vector{Vector{Float64}}
    delta_m::Vector{Union{Nothing, Matrix{Float64}}}
    k_in::Vector{ComplexF64}
    η_in::Vector{ComplexF64}
end

_node_count(n::Union{_RealNodes, _ComplexNodes}) = length(n.energies)

# Real nodes: one evaluation for each node, t̃ = conj(t).
function _fill_inputs!(inp::_SectorInputs, spec::ProblemSpec, s::Int, blk, nodes::_RealNodes)
    sector_spec = spec.sectors[s]
    n_ch = blk.n_ch
    n_node = _node_count(nodes)
    _resize_inputs!(inp, n_node)
    fill!(inp.iΔ, 0)
    p_sqrt = Vector{Float64}(undef, n_ch)
    ω = Vector{ComplexF64}(undef, n_ch)
    @inbounds for n in 1:n_node
        inp.node[n] = n
        inp.target[n] = 0
        inp.e[n] = nodes.e_x[n]
        per_pair = nodes.coulomb[n]
        for c in 1:n_ch
            pv, sv, cv, spv = per_pair[sector_spec.pair_indices[c]]
            l = sector_spec.ells[c] + 1
            inp.L[c, n] = (sv[l] - sector_spec.boundary_conditions[c]) + im * pv[l]
            p_sqrt[c] = pv[l] > 0.0 ? sqrt(pv[l]) : 0.0
            ω[c] = cv[l] - im * spv[l]
        end
        for (k, i) in enumerate(blk.in_ch), j in 1:n_ch
            tr = first(blk.tr_range) + (i - 1) * n_ch + j - 1
            ph = nodes.phase[tr, n]
            δ_el = spec.transitions[tr].is_elastic ? 1.0 : 0.0
            inp.c[k, j, n] = ph * (δ_el - (i == j ? ω[i] * ω[j] : zero(ComplexF64)))
            inp.κ[k, j, n] = -ph * ω[i] * ω[j] * 2im * p_sqrt[i] * p_sqrt[j]
        end
    end
    return inp
end

# Nodes of an analytic fold. A contour node z_n takes two evaluations: t at z_n, and t̃
# from the mirror point conj(z_n). A real remainder node takes one evaluation.
function _fill_inputs!(inp::_SectorInputs, spec::ProblemSpec, s::Int, blk, nodes::_ComplexNodes, sector::SectorParams{Float64})
    sector_spec = spec.sectors[s]
    n_ch = blk.n_ch
    s0 = spec.pairs[1].separation_energy_mev
    n_node = _node_count(nodes)
    _resize_inputs!(inp, n_node + nodes.n_circle)
    fill!(inp.iΔ, 0)
    if sector.observed
        δm = nodes.delta_m[s]
        δm === nothing || (inp.iΔ .= im .* δm)
    else
        for j in axes(inp.iΔ, 1)
            inp.iΔ[j, j] = im * nodes.half_widths[s][j]
        end
    end
    fill!(inp.c, 0)
    function set!(k, n, shift, pen, amp, pot, energy, target)
        inp.node[k] = n
        inp.target[k] = target
        inp.e[k] = energy + s0
        @inbounds for c in 1:n_ch
            pi, li = sector_spec.pair_indices[c], sector_spec.ells[c] + 1
            inp.L[c, k] = shift[pi, li] - sector_spec.boundary_conditions[c] + im * pen[pi, li]
        end
        @inbounds for (r, i) in enumerate(blk.in_ch)
            a_i = amp[sector_spec.pair_indices[i], sector_spec.ells[i] + 1]
            for j in 1:n_ch
                a_j = amp[sector_spec.pair_indices[j], sector_spec.ells[j] + 1]
                inp.κ[r, j, k] = -2im * a_i * a_j
            end
            inp.c[r, i, k] = pot[sector_spec.pair_indices[i], sector_spec.ells[i] + 1]
        end
        return nothing
    end
    k = 0
    for n in 1:n_node
        z = nodes.energies[n]
        coul = nodes.coulomb[n]
        if n <= nodes.n_circle
            set!(k += 1, n, coul.shift, coul.penetrability, coul.amplitude, coul.potential, z, Int8(1))
            set!(k += 1, n, nodes.shift_mirror[n], nodes.penetrability_mirror[n], coul.amplitude_mirror, coul.potential_mirror, conj(z), Int8(2))
        else
            set!(k += 1, n, coul.shift, coul.penetrability, coul.amplitude, coul.potential, z, Int8(0))
        end
    end
    return inp
end

# t and t̃ of one sector at the real nodes `nodes[idx]`: (n_ch^2 x length(idx)) each.
function _sector_node_t(
        spec::ProblemSpec, s::Int, blk::_SectorBlock, sector::SectorParams{T}, nodes::_RealNodes, idx
    ) where {T}
    CT = complex(float(T))
    sector_spec = spec.sectors[s]
    n_ch = blk.n_ch
    brune_state = sector.observed ? brune_sector_state(spec, sector_spec, sector) : nothing
    t = Matrix{CT}(undef, n_ch * n_ch, length(idx))
    p_c = Vector{Float64}(undef, n_ch)
    s_c = similar(p_c)
    c_c = similar(p_c)
    sp_c = similar(p_c)
    for (col, n) in enumerate(idx)
        per_pair = nodes.coulomb[n]
        for c in 1:n_ch
            pv, sv, cv, spv = per_pair[sector_spec.pair_indices[c]]
            l = sector_spec.ells[c] + 1
            p_c[c], s_c[c], c_c[c], sp_c[c] = pv[l], sv[l], cv[l], spv[l]
        end
        u = _sector_collision_real(sector_spec, sector, brune_state, p_c, s_c, c_c, sp_c, nodes.e_x[n])
        k = 0
        for i in 1:n_ch, j in 1:n_ch
            k += 1
            tr = first(blk.tr_range) + k - 1
            δ = spec.transitions[tr].is_elastic ? one(CT) : zero(CT)
            t[k, col] = nodes.phase[tr, n] * (δ - u[i, j])
        end
    end
    return t, conj.(t)
end

function _sector_node_t(
        spec::ProblemSpec, s::Int, blk::_SectorBlock, sector::SectorParams{T}, nodes::_ComplexNodes, idx
    ) where {T}
    CT = complex(float(T))
    sector_spec = spec.sectors[s]
    n_ch = blk.n_ch
    brune_state, shifted = _sector_broadened(spec, sector_spec, sector, nodes.half_widths[s])
    δm = nodes.delta_m[s]
    t = Matrix{CT}(undef, n_ch * n_ch, length(idx))
    tt = Matrix{CT}(undef, n_ch * n_ch, length(idx))
    for (col, n) in enumerate(idx)
        z = nodes.energies[n]
        coul = nodes.coulomb[n]
        a = _sector_fold_t(
            spec, sector_spec, sector, brune_state, δm, shifted,
            coul.shift, coul.penetrability, coul.amplitude, coul.potential, z,
        )
        b = _sector_fold_t(
            spec, sector_spec, sector, brune_state, δm, shifted,
            nodes.shift_mirror[n], nodes.penetrability_mirror[n], coul.amplitude_mirror, coul.potential_mirror, conj(z),
        )
        k = 0
        for i in 1:n_ch, j in 1:n_ch
            k += 1
            t[k, col] = a[i, j]
            tt[k, col] = conj(b[i, j])
        end
    end
    return t, tt
end

# --------------------------------------------------------------------------
# Linearized data groups
# --------------------------------------------------------------------------

struct _Linearized{N, OP}
    nodes::N
    pair_node::Vector{Int}
    pair_col::Vector{Int}
    tables::Vector{Union{_AngularTables, _WindowTables}}
    col_ep::Vector{Int}
    geom::Vector{ComplexF64}
    r::Vector{ComplexF64}
    u::Matrix{ComplexF64}   # (n_inter, n_pair)
    v::Matrix{ComplexF64}
    A::OP          # (n_out, n_pair): a sparse matrix or a `_FoldOp`
    node_pairs::Vector{Vector{Int}}
end

function _attach_form_terms(
        spec::ProblemSpec, nodes, pair_node, pair_col, tables, col_ep, A
    )
    inter_idx = _interference_transitions(spec)
    inter_coeffs = _interference_power_coefficients(spec)
    n_pair = length(pair_node)
    geom = Vector{ComplexF64}(undef, n_pair)
    r = Vector{ComplexF64}(undef, n_pair)
    u = Matrix{ComplexF64}(undef, length(inter_idx), n_pair)
    v = similar(u)
    for k in 1:n_pair
        n, c = pair_node[k], pair_col[k]
        g, rr, uu, vv = _form_terms(spec, tables[c], nodes.k_in[n], nodes.η_in[n], col_ep[c], inter_idx, inter_coeffs)
        geom[k], r[k] = g, rr
        u[:, k] = uu
        v[:, k] = vv
    end
    node_pairs = [Int[] for _ in 1:_node_count(nodes)]
    for (k, n) in enumerate(pair_node)
        push!(node_pairs[n], k)
    end
    return _Linearized(nodes, pair_node, pair_col, tables, col_ep, geom, r, u, v, A, node_pairs)
end

# A real-axis group (unfolded, quadrature fold, acceptance or 2-D kernel).
function _linearize_real(spec::ProblemSpec, g::_Group)
    scale = _unit_scale(:barn)
    node_of = Dict{Float64, Int}()
    energies = Float64[]
    col_of = Dict{Tuple{Float64, Float64, Int}, Int}()
    tables = Union{_AngularTables, _WindowTables}[]
    col_ep = Int[]
    pair_of = Dict{Tuple{Int, Int}, Int}()
    pair_node = Int[]
    pair_col = Int[]
    rows = Int[]
    cols = Int[]
    vals = ComplexF64[]

    node!(e) = get!(node_of, e) do
        push!(energies, e)
        length(energies)
    end
    function col!(θ, hw, ep)
        return get!(col_of, (θ, hw, ep)) do
            push!(tables, isnan(hw) ? _angular_tables(spec, θ, ep) : _window_tables(spec, θ, hw, ep))
            push!(col_ep, ep)
            length(tables)
        end
    end
    function add!(q, e, θ, hw, ep, w)
        n = node!(e)
        c = col!(θ, hw, ep)
        k = get!(pair_of, (n, c)) do
            push!(pair_node, n)
            push!(pair_col, c)
            length(pair_node)
        end
        push!(rows, q)
        push!(cols, k)
        push!(vals, scale * w)
        return nothing
    end

    n_out = length(g.energies_mev)
    hw_all = if g.acceptance === nothing
        fill(NaN, n_out)
    else
        h = g.acceptance.half_width_deg
        h isa Real ? fill(Float64(h), n_out) : (length(h) == 1 ? fill(h[1], n_out) : Float64.(h))
    end
    f = g.fold
    if f isa UnfoldedBatch
        for (ep, sl) in f.exit_pair_slices, q in sl
            add!(q, f.unique_energies_mev[f.energy_index[q]], g.theta_deg[q], hw_all[q], ep, 1.0)
        end
    elseif g.kernel !== nothing
        kern = g.kernel
        rowwise = ndims(kern.delta_energy_mev) == 2
        for q in 1:n_out
            de = rowwise ? view(kern.delta_energy_mev, q, :) : kern.delta_energy_mev
            dt = rowwise ? view(kern.delta_theta_deg, q, :) : kern.delta_theta_deg
            w = rowwise ? view(kern.weight, q, :) : kern.weight
            for j in eachindex(w)
                add!(q, g.energies_mev[q] + de[j], g.theta_deg[q] + dt[j], hw_all[q], g.exit_pair, w[j])
            end
        end
    elseif f isa EnergyConvolution
        rowwise = ndims(f.delta_energy_mev) == 2
        for q in 1:n_out
            de = rowwise ? view(f.delta_energy_mev, q, :) : f.delta_energy_mev
            w = rowwise ? view(f.weight, q, :) : f.weight
            for j in eachindex(w)
                add!(q, g.energies_mev[q] + de[j], g.theta_deg[q], hw_all[q], g.exit_pair, w[j])
            end
        end
    else
        for q in 1:n_out
            add!(q, g.energies_mev[q], g.theta_deg[q], hw_all[q], g.exit_pair, 1.0)
        end
    end
    A = sparse(rows, cols, vals, n_out, length(pair_node))
    return _attach_form_terms(spec, _real_nodes(spec, energies), pair_node, pair_col, tables, col_ep, A)
end

# The output map of an analytic-fold group: σ_i = Re Σ_h w_ih Σ_e W[q, e] E[(θ_q - 1) n_e + e]
# with q = (i, h) the Gauss-Hermite rows. `W` holds the circle coefficients
# 2 dz_c (kernel[q, c] - Σ_k fold_weights[q, k] cauchy[k, c]) and the fold weights of
# the remainder nodes, times the unit scale. The rows of one angle column θ form one
# dense block, so each product is one matrix product for each angle.
struct _FoldOp
    n_pt::Int
    n_e::Int
    rows::Vector{Vector{Int}}        # the rows q of each angle
    W::Vector{Matrix{ComplexF64}}    # (length(rows[θ]), n_e) for each angle
    q_point::Vector{Int}
    q_weight::Vector{Float64}
end

_op_apply(A::SparseMatrixCSC, E::AbstractVector) = real.(A * E)
_op_adjoint(A::SparseMatrixCSC, w::AbstractVector) = transpose(A) * w
_op_apply_mat(A::SparseMatrixCSC, δE::AbstractMatrix) = real.(A * δE)

function _op_apply(A::_FoldOp, E::AbstractVector)
    σ = zeros(A.n_pt)
    for (θ, qs) in enumerate(A.rows)
        isempty(qs) && continue
        v = A.W[θ] * view(E, ((θ - 1) * A.n_e + 1):(θ * A.n_e))
        @inbounds for (m, q) in enumerate(qs)
            σ[A.q_point[q]] += A.q_weight[q] * real(v[m])
        end
    end
    return σ
end

function _op_adjoint(A::_FoldOp, w::AbstractVector)
    a = zeros(ComplexF64, A.n_e * length(A.rows))
    for (θ, qs) in enumerate(A.rows)
        isempty(qs) && continue
        wq = Float64[A.q_weight[q] * w[A.q_point[q]] for q in qs]
        mul!(view(a, ((θ - 1) * A.n_e + 1):(θ * A.n_e)), transpose(A.W[θ]), wq)
    end
    return a
end

function _op_apply_mat(A::_FoldOp, δE::AbstractMatrix)
    J = zeros(A.n_pt, size(δE, 2))
    for (θ, qs) in enumerate(A.rows)
        isempty(qs) && continue
        V = A.W[θ] * view(δE, ((θ - 1) * A.n_e + 1):(θ * A.n_e), :)
        @inbounds for col in axes(J, 2), (m, q) in enumerate(qs)
            J[A.q_point[q], col] += A.q_weight[q] * real(V[m, col])
        end
    end
    return J
end

# The parts of an analytic-fold group that do not depend on the parameters: the
# remainder nodes with their Coulomb values and form terms, the angle tables and the
# Gauss-Hermite rows of each angle.
struct _FoldCache
    fold::AnalyticFold
    coulomb::Vector{_CoulombValues{ComplexF64}}
    k_in::Vector{ComplexF64}
    η_in::Vector{ComplexF64}
    tables::Vector{Union{_AngularTables, _WindowTables}}
    col_ep::Vector{Int}
    geom::Matrix{ComplexF64}          # (n_node, n_theta)
    r::Matrix{ComplexF64}
    u::Array{ComplexF64, 3}           # (n_inter, n_node, n_theta)
    v::Array{ComplexF64, 3}
    rows::Vector{Vector{Int}}
    q_point::Vector{Int}
    q_weight::Vector{Float64}
    fw::Vector{Matrix{Float64}}       # fold_weights[rows[θ], :]
end

function _entrance_k_and_η(spec::ProblemSpec, z::ComplexF64)
    entrance = spec.pairs[1]
    k = sqrt(2.0 * entrance.reduced_mass_mev * z) / HBAR_C_MEV_FM
    η = entrance.charge_product == 0 ? 0.0 + 0.0im :
        FINE_STRUCTURE_CONSTANT * entrance.charge_product * entrance.reduced_mass_mev / (HBAR_C_MEV_FM * k)
    return ComplexF64(k), ComplexF64(η)
end

function _FoldCache(spec::ProblemSpec, fold::AnalyticFold, exit_pair::Int)
    nodes = fold.node_energies_mev
    coulomb = [_eval_coulomb_single(fold, ComplexF64(e), e) for e in nodes]
    kη = [_entrance_k_and_η(spec, ComplexF64(e)) for e in nodes]
    k_in, η_in = first.(kη), last.(kη)
    θ = fold.theta_deg
    n_theta = length(θ)
    ep_slices = isempty(fold.exit_pairs) ? [(exit_pair, 1:n_theta)] : collect(zip(fold.exit_pairs, fold.exit_angle_slices))
    tables = Vector{Union{_AngularTables, _WindowTables}}(undef, n_theta)
    col_ep = Vector{Int}(undef, n_theta)
    for (ep, sl) in ep_slices, k in sl
        tables[k] = fold.windowed ? _window_tables(spec, θ[k], fold.half_width_deg[k], ep) : _angular_tables(spec, θ[k], ep)
        col_ep[k] = ep
    end
    inter_idx = _interference_transitions(spec)
    inter_coeffs = _interference_power_coefficients(spec)
    n_node = length(nodes)
    geom = zeros(ComplexF64, n_node, n_theta)
    r = zeros(ComplexF64, n_node, n_theta)
    u = zeros(ComplexF64, length(inter_idx), n_node, n_theta)
    v = zeros(ComplexF64, length(inter_idx), n_node, n_theta)
    for j in 1:n_theta, n in 1:n_node
        g, rr, uu, vv = _form_terms(spec, tables[j], k_in[n], η_in[n], col_ep[j], inter_idx, inter_coeffs)
        geom[n, j], r[n, j] = g, rr
        u[:, n, j] = uu
        v[:, n, j] = vv
    end
    n_pt, n_herm = size(fold.node_weight)
    rows = [Int[] for _ in 1:n_theta]
    q_point = zeros(Int, n_pt * n_herm)
    q_weight = zeros(n_pt * n_herm)
    for i in 1:n_pt, h in 1:n_herm
        q = (i - 1) * n_herm + h
        w = fold.node_weight[i, h]
        w == 0.0 && continue
        push!(rows[fold.angle_index[q]], q)
        q_point[q] = i
        q_weight[q] = w
    end
    fw = [fold.fold_weights[qs, :] for qs in rows]
    return _FoldCache(fold, coulomb, k_in, η_in, tables, col_ep, geom, r, u, v, rows, q_point, q_weight, fw)
end

# An analytic-fold group at the primal point: contour nodes on the circles around the
# poles, then the remainder nodes.
function _linearize_fold(spec::ProblemSpec, params::Params{Float64}, cache::_FoldCache)
    fold = cache.fold
    bstate = _build_broadened_state(spec, params, fold)
    geo = _fold_geometry(spec, bstate, fold)
    n_cpts = length(geo.dz)
    n_node = length(fold.node_energies_mev)
    n_e = n_cpts + n_node
    n_theta = length(cache.tables)
    energies = geo.energies

    coulomb = Vector{_CoulombValues{ComplexF64}}(undef, n_e)
    k_in = Vector{ComplexF64}(undef, n_e)
    η_in = Vector{ComplexF64}(undef, n_e)
    _foreach_chunk(n_cpts) do range
        for c in range
            coulomb[c] = _eval_coulomb_single(fold, energies[c], geo.ref_reals[c])
            k_in[c], η_in[c] = _entrance_k_and_η(spec, energies[c])
        end
    end
    coulomb[(n_cpts + 1):end] = cache.coulomb
    k_in[(n_cpts + 1):end] = cache.k_in
    η_in[(n_cpts + 1):end] = cache.η_in
    nodes = _ComplexNodes(
        n_cpts,
        energies,
        coulomb,
        [conj.(c.shift) for c in coulomb],
        [conj.(c.penetrability) for c in coulomb],
        bstate.half_widths,
        bstate.delta_m,
        k_in,
        η_in,
    )

    pair_node = Int[e for j in 1:n_theta for e in 1:n_e]
    pair_col = Int[j for j in 1:n_theta for e in 1:n_e]
    inter_idx = _interference_transitions(spec)
    inter_coeffs = _interference_power_coefficients(spec)
    n_pair = n_e * n_theta
    geom = Vector{ComplexF64}(undef, n_pair)
    r = Vector{ComplexF64}(undef, n_pair)
    u = Matrix{ComplexF64}(undef, length(inter_idx), n_pair)
    v = similar(u)
    for j in 1:n_theta
        base = (j - 1) * n_e
        for c in 1:n_cpts
            g, rr, uu, vv = _form_terms(spec, cache.tables[j], k_in[c], η_in[c], cache.col_ep[j], inter_idx, inter_coeffs)
            geom[base + c], r[base + c] = g, rr
            u[:, base + c] = uu
            v[:, base + c] = vv
        end
        for n in 1:n_node
            geom[base + n_cpts + n] = cache.geom[n, j]
            r[base + n_cpts + n] = cache.r[n, j]
            u[:, base + n_cpts + n] = view(cache.u, :, n, j)
            v[:, base + n_cpts + n] = view(cache.v, :, n, j)
        end
    end
    node_pairs = [Int[] for _ in 1:n_e]
    for (k, n) in enumerate(pair_node)
        push!(node_pairs[n], k)
    end

    # The output map, one dense block of rows for each angle.
    scale = _unit_scale(:barn)
    W = Vector{Matrix{ComplexF64}}(undef, n_theta)
    cauchy_re = real.(geo.cauchy)
    cauchy_im = imag.(geo.cauchy)
    for (j, qs) in enumerate(cache.rows)
        fw = cache.fw[j]
        Wj = Matrix{ComplexF64}(undef, length(qs), n_e)
        if n_cpts > 0 && !isempty(qs)
            fc_re = fw * cauchy_re
            fc_im = fw * cauchy_im
            @inbounds for c in 1:n_cpts, (m, q) in enumerate(qs)
                Wj[m, c] = (2.0 * scale) * (geo.kernel[q, c] - complex(fc_re[m, c], fc_im[m, c])) * geo.dz[c]
            end
        end
        @inbounds for k in 1:n_node, m in eachindex(qs)
            Wj[m, n_cpts + k] = scale * fw[m, k]
        end
        W[j] = Wj
    end
    A = _FoldOp(size(fold.node_weight, 1), n_e, cache.rows, W, cache.q_point, cache.q_weight)
    return _Linearized(nodes, pair_node, pair_col, cache.tables, cache.col_ep, geom, r, u, v, A, node_pairs)
end

# --------------------------------------------------------------------------
# ForwardDiff with a fixed chunk size
# --------------------------------------------------------------------------

# `ForwardDiff` compiles the whole Brune map again for each chunk size, and its default
# chunk size follows the input length. The sectors use one of two chunk sizes instead:
# the input is padded with unused entries up to the chunk size.
_ad_chunk(n::Int) = n <= 4 ? 4 : 8

function _padded(f, θ::Vector{Float64})
    n = length(θ)
    c = _ad_chunk(n)
    θp = n >= c ? θ : vcat(θ, zeros(c - n))
    return y -> f(view(y, 1:n)), θp, c
end

function _fixed_gradient(f, θ::Vector{Float64})
    fp, θp, c = _padded(f, θ)
    cfg = ForwardDiff.GradientConfig(fp, θp, ForwardDiff.Chunk{c}())
    return ForwardDiff.gradient(fp, θp, cfg)[1:length(θ)]
end

function _fixed_jacobian(f, θ::Vector{Float64})
    fp, θp, c = _padded(f, θ)
    cfg = ForwardDiff.JacobianConfig(fp, θp, ForwardDiff.Chunk{c}())
    return ForwardDiff.jacobian(fp, θp, cfg)[:, 1:length(θ)]
end

function _fixed_hessian(f, θ::Vector{Float64})
    fp, θp, c = _padded(f, θ)
    result = DiffResults.HessianResult(θp)
    cfg = ForwardDiff.HessianConfig(fp, result, θp, ForwardDiff.Chunk{c}())
    result = ForwardDiff.hessian!(result, fp, θp, cfg)
    n = length(θ)
    return DiffResults.gradient(result)[1:n], DiffResults.hessian(result)[1:n, 1:n]
end

# --------------------------------------------------------------------------
# Workspace
# --------------------------------------------------------------------------

# Buffers of one data group. A real-axis group has fixed nodes, so its linearization
# and response inputs are computed once. An analytic-fold group moves its contour with
# the poles, so it is linearized again at each point.
mutable struct _GroupWork
    fixed::Bool
    fold::Union{Nothing, _FoldCache}
    lin::Union{Nothing, _Linearized}
    inputs::Vector{_SectorInputs}
    t::Matrix{ComplexF64}       # (n_tr, n_node); only the used transitions are set
    tt::Matrix{ComplexF64}
    tbar::Matrix{ComplexF64}
    ttbar::Matrix{ComplexF64}
    E::Vector{ComplexF64}       # E_p of each pair
    gtn::Matrix{ComplexF64}     # ∂E_p/∂t on the nuclear transitions of the pair's exit pair
    gttn::Matrix{ComplexF64}    # ∂E_p/∂t̃
    cols::Vector{Vector{Int}}   # the pairs of each angle column
end

# Hessian buffers of the cross-sector bilinear term of one sector: Re Σ Dtᵀ (G Dtt) for
# the rows of the sector, as a real batch.
mutable struct _CrossWork
    Ub::Matrix{Float64}         # (rows, n_s)
    Vb::Matrix{Float64}         # (rows, n)
    n_batch::Int
    C::Matrix{Float64}          # (n_s, n)
end

const _CROSS_BATCH_ROWS = 512

"""
    _DerivWorkspace(p::Problem)

Buffers and fixed data for `_sector_derivatives!`. Build one workspace for each
problem and reuse it for all evaluations. A workspace is not thread-safe.
"""
mutable struct _DerivWorkspace
    problem::Problem
    blocks::Vector{_SectorBlock}
    works::Vector{_SectorWork}
    groups::Vector{_GroupWork}
    nuc::Vector{Vector{Int}}                       # nuclear transitions of each exit pair
    inter_idx::Vector{Int}
    inter_coeffs::Matrix{Float64}
    inter_pos::Vector{Int}                         # positions of `inter_idx` in nuc[1]
    ep_rows::Vector{Vector{Tuple{Vector{Int}, Vector{Int}}}}  # [ep][s] = (used rows u, positions in nuc[ep])
    cross::Vector{Union{Nothing, _CrossWork}}
end

function _DerivWorkspace(p::Problem)
    spec = p.spec
    blocks = _sector_blocks(p)
    works = [_SectorWork(blk.n_ch, blk.n_lvl, blk.in_ch) for blk in blocks]
    n_tr = length(spec.transitions)
    nuc = [_nuclear_transitions(spec, ep) for ep in eachindex(spec.pairs)]
    inter_idx = _interference_transitions(spec)
    pos1 = Dict(tr => i for (i, tr) in enumerate(nuc[1]))
    all(in(keys(pos1)), inter_idx) || error("an interference transition is not a nuclear transition of the entrance pair")
    inter_pos = Int[pos1[i] for i in inter_idx]
    ep_rows = map(nuc) do list
        pos = Dict(tr => i for (i, tr) in enumerate(list))
        map(blocks) do blk
            u = Int[k for (k, tr) in enumerate(blk.used_tr) if haskey(pos, tr)]
            (u, Int[pos[blk.used_tr[k]] for k in u])
        end
    end
    groups = _GroupWork[]
    for g in p.groups
        fixed = !(g.fold isa AnalyticFold)
        lin = fixed ? _linearize_real(spec, g) : nothing
        inputs = [_SectorInputs(blk.n_ch, length(blk.in_ch), blk.n_lvl, 0) for blk in blocks]
        if fixed
            for (s, blk) in enumerate(blocks)
                _fill_inputs!(inputs[s], spec, s, blk, lin.nodes)
            end
        end
        z = zeros(ComplexF64, 0, 0)
        cache = fixed ? nothing : _FoldCache(spec, g.fold, g.exit_pair)
        gw = _GroupWork(fixed, cache, lin, inputs, z, z, z, z, ComplexF64[], z, z, Vector{Int}[])
        fixed && _size_group!(gw, lin, n_tr, nuc)
        push!(groups, gw)
    end
    return _DerivWorkspace(
        p, blocks, works, groups, nuc, inter_idx, _interference_power_coefficients(spec), inter_pos, ep_rows,
        Union{Nothing, _CrossWork}[nothing for _ in blocks],
    )
end

function _size_group!(gw::_GroupWork, lin::_Linearized, n_tr::Int, nuc::Vector{Vector{Int}})
    n_node = _node_count(lin.nodes)
    n_pair = length(lin.pair_node)
    if size(gw.t) != (n_tr, n_node)
        gw.t = zeros(ComplexF64, n_tr, n_node)
        gw.tt = zeros(ComplexF64, n_tr, n_node)
        gw.tbar = zeros(ComplexF64, n_tr, n_node)
        gw.ttbar = zeros(ComplexF64, n_tr, n_node)
    end
    n_nuc = maximum(ep -> length(nuc[ep]), unique(lin.col_ep))
    if size(gw.gtn) != (n_nuc, n_pair)
        gw.E = zeros(ComplexF64, n_pair)
        gw.gtn = zeros(ComplexF64, n_nuc, n_pair)
        gw.gttn = zeros(ComplexF64, n_nuc, n_pair)
    end
    gw.cols = [Int[] for _ in lin.tables]
    for (k, c) in enumerate(lin.pair_col)
        push!(gw.cols[c], k)
    end
    gw.lin = lin
    return gw
end

function _cross_work!(ws::_DerivWorkspace, s::Int, n::Int)
    n_s = length(ws.blocks[s].x_index)
    cw = ws.cross[s]
    if cw === nothing || size(cw.C) != (n_s, n)
        rows = max(_CROSS_BATCH_ROWS, 2 * length(ws.blocks[s].used_tr))
        cw = _CrossWork(zeros(rows, n_s), zeros(rows, n), 0, zeros(n_s, n))
        ws.cross[s] = cw
    end
    fill!(cw.C, 0)
    cw.n_batch = 0
    return cw
end

function _cross_flush!(cw::_CrossWork)
    k = cw.n_batch
    k == 0 && return cw
    mul!(cw.C, transpose(view(cw.Ub, 1:k, :)), view(cw.Vb, 1:k, :), true, true)
    cw.n_batch = 0
    return cw
end

# --------------------------------------------------------------------------
# Forms and their first derivatives
# --------------------------------------------------------------------------

# E_p at every pair, and ∂E_p/∂t, ∂E_p/∂t̃ on the nuclear transitions of the pair's
# exit pair. The nuclear matrices are symmetric, so ∂E/∂t = geom N t̃ and
# ∂E/∂t̃ = geom N t. The pairs of one angle column share N, so each column takes two
# matrix products.
function _group_forms!(ws::_DerivWorkspace, gw::_GroupWork, lin::_Linearized)
    t, tt = gw.t, gw.tt
    @inbounds for (c, ks) in enumerate(gw.cols)
        isempty(ks) && continue
        ep = lin.col_ep[c]
        idx = ws.nuc[ep]
        n_idx = length(idx)
        Nm = lin.tables[c].nuclear
        T = Matrix{ComplexF64}(undef, n_idx, length(ks))
        TT = similar(T)
        for (q, k) in enumerate(ks), (i, tr) in enumerate(idx)
            T[i, q] = t[tr, lin.pair_node[k]]
            TT[i, q] = tt[tr, lin.pair_node[k]]
        end
        NTT = Nm * TT
        NT = Nm * T
        for (q, k) in enumerate(ks)
            n = lin.pair_node[k]
            geom = lin.geom[k]
            bil = zero(ComplexF64)
            for i in 1:n_idx
                bil += T[i, q] * NTT[i, q]
                gw.gtn[i, k] = geom * NTT[i, q]
                gw.gttn[i, k] = geom * NT[i, q]
            end
            lin_t = zero(ComplexF64)
            if ep == 1
                for (m, i) in enumerate(ws.inter_idx)
                    lin_t += lin.u[m, k] * tt[i, n] - lin.v[m, k] * t[i, n]
                    pos = ws.inter_pos[m]
                    gw.gtn[pos, k] += geom * lin.v[m, k] / 2im
                    gw.gttn[pos, k] -= geom * lin.u[m, k] / 2im
                end
            end
            gw.E[k] = geom * (bil + lin.r[k] - lin_t / 2im)
        end
    end
    return gw
end

# --------------------------------------------------------------------------
# Derivatives
# --------------------------------------------------------------------------

# Call `f(s)` for each sector `s`, on all Julia threads. Each call must write only to
# the buffers of its own sector: its `_SectorWork`, its `_SectorInputs` and its own
# rows of the group arrays (the transitions of two sectors never overlap). The larger
# sectors start first.
function _foreach_sector(f, blocks::Vector{_SectorBlock})
    cost = [blk.n_ch^3 + blk.n_lvl^3 + blk.n_ch^2 * blk.n_lvl for blk in blocks]
    _foreach_task(f, sortperm(cost; rev = true))
    return nothing
end

# Write t (and t̃) of evaluation `k` of sector block `blk` from X_in.
@inline function _store_t!(gw::_GroupWork, blk::_SectorBlock, w::_SectorWork, inp::_SectorInputs, k::Int)
    n = inp.node[k]
    target = inp.target[k]
    C = blk.n_ch
    @inbounds for j in 1:C, r in eachindex(blk.in_ch)
        v = inp.c[r, j, k] + inp.κ[r, j, k] * w.X[r, j]
        tr = blk.used_tr[(r - 1) * C + j]
        target != 2 && (gw.t[tr, n] = v)
        target != 1 && (gw.tt[tr, n] = conj(v))
    end
    return nothing
end

# Set the cotangent X̄_r of evaluation `k` from the cotangents of t and t̃.
@inline function _load_xbar!(w::_SectorWork, gw::_GroupWork, blk::_SectorBlock, inp::_SectorInputs, k::Int)
    n = inp.node[k]
    target = inp.target[k]
    C = blk.n_ch
    @inbounds for j in 1:C, r in eachindex(blk.in_ch)
        tr = blk.used_tr[(r - 1) * C + j]
        v = target == 0 ? gw.tbar[tr, n] + conj(gw.ttbar[tr, n]) :
            target == 1 ? gw.tbar[tr, n] : conj(gw.ttbar[tr, n])
        w.Xbar[r, j] = inp.κ[r, j, k] * v
    end
    return nothing
end

"""
    _sector_derivatives(p, x; brune_weight, smoothness_weight, hessian=true)
    _sector_derivatives!(ws::_DerivWorkspace, x; brune_weight, smoothness_weight, gradient=true, hessian=true)

Return `(value, valid, chi2, gradient, hessian)` of the fit objective `_objective` at
`x`, with sector-factored analytic derivatives. `gradient` and `hessian` are `nothing`
when they are not requested. When `x` is outside the domain (`valid` is `false`), the
function does not evaluate the forward model: `value` is `Inf`, `chi2` is `NaN` and the
derivatives are `nothing`.

The method with a workspace reuses its buffers; use it in loops. With
`gradient=false` it gives only the value, as a fast `chi2` for trial points.
"""
function _sector_derivatives(p::Problem, x::AbstractVector{<:Real}; kw...)
    return _sector_derivatives!(_DerivWorkspace(p), x; kw...)
end

function _sector_derivatives!(
        ws::_DerivWorkspace, x::AbstractVector{<:Real};
        brune_weight::Real, smoothness_weight::Real, gradient::Bool = true, hessian::Bool = true,
    )
    hessian && !gradient && throw(ArgumentError("a Hessian needs the gradient"))
    p = ws.problem
    _require_values(p)
    spec = p.spec
    xf = Vector{Float64}(x)
    params = params_at(p, xf)
    blocks = ws.blocks
    n = n_free(p)
    n_tr = length(spec.transitions)

    # Penalties and the valid domain.
    value_pen = 0.0
    valid = true
    use_brune = brune_weight != 0 && _has_variable_brune_edge(spec)
    if use_brune
        ld = brune_log_det(spec, params)
        isfinite(ld) || (valid = false)
        value_pen -= brune_weight * ld
    end
    if !isempty(p.smoothness_specs)
        pen, ok = background_smoothness_penalty(spec, params, p.smoothness_specs, p.smoothness_arrays, smoothness_weight)
        valid &= ok
        value_pen += pen
    end
    # Outside the domain the forward model is not defined (the pole search needs a
    # positive-definite Brune N): reject the point before the forward pass.
    valid || return (value = Inf, valid = false, chi2 = NaN, gradient = nothing, hessian = nothing)

    for (s, w) in enumerate(ws.works)
        _set_z!(w, _sector_z(spec, s, params.sectors[s]), _decoupled_levels(params.sectors[s]))
    end

    # Linearize each group and evaluate t and t̃ at every node.
    chi2_value = 0.0
    weights = Vector{Vector{Float64}}(undef, length(p.groups))
    for (gi, (gw, g)) in enumerate(zip(ws.groups, p.groups))
        if !gw.fixed
            lin = _linearize_fold(spec, params, gw.fold)
            _size_group!(gw, lin, n_tr, ws.nuc)
        end
        lin = gw.lin
        # For the gradient, keep the primal state, so that the adjoint does not compute
        # it again. The Hessian path computes it again in its own pass.
        keep = gradient && !hessian
        nodes = lin.nodes
        _foreach_sector(blocks) do s
            blk = blocks[s]
            w = ws.works[s]
            inp = gw.inputs[s]
            gw.fixed || _fill_inputs!(inp, spec, s, blk, nodes, params.sectors[s])
            keep && _size_primal_cache!(inp, blk)
            for k in 1:_n_eval(inp)
                _resp_primal!(w, blk, inp, k)
                _store_t!(gw, blk, w, inp, k)
                keep && _save_primal!(inp, w, blk, k)
            end
        end
        _group_forms!(ws, gw, lin)
        σ = _op_apply(lin.A, gw.E)
        r = (σ .- g.values) ./ g.sigma
        chi2_value += sum(abs2, r)
        weights[gi] = 2.0 .* r ./ g.sigma
    end
    value = chi2_value + value_pen
    gradient || return (value = value, valid = true, chi2 = chi2_value, gradient = nothing, hessian = nothing)

    # Z tangents of each sector (cheap: no nodes).
    if hessian
        for (s, blk) in enumerate(blocks)
            isempty(blk.x_index) && continue
            w = ws.works[s]
            h = _hess_work!(w, length(blk.x_index))
            zf = θ -> _z_flat(_sector_z(spec, s, _sector_with(params.sectors[s], blk.local_index, θ)))
            _set_z_tangents!(h, _fixed_jacobian(zf, xf[blk.x_index]), blk.n_ch, blk.n_lvl)
            fill!(h.P, 0)
            h.n_batch = 0
        end
    end
    H = hessian ? zeros(n, n) : nothing
    crosses = hessian ? [isempty(blk.x_index) ? nothing : _cross_work!(ws, s, n) for (s, blk) in enumerate(blocks)] : nothing

    for (gi, (gw, g)) in enumerate(zip(ws.groups, p.groups))
        lin = gw.lin
        a = _op_adjoint(lin.A, weights[gi])
        fill!(gw.tbar, 0)
        fill!(gw.ttbar, 0)
        # Each node takes the cotangents of its own pairs, in the order of the pairs.
        _foreach_chunk(length(lin.node_pairs)) do range
            @inbounds for nd in range, k in lin.node_pairs[nd]
                idx = ws.nuc[lin.col_ep[lin.pair_col[k]]]
                ak = a[k]
                for (i, tr) in enumerate(idx)
                    gw.tbar[tr, nd] += ak * gw.gtn[i, k]
                    gw.ttbar[tr, nd] += ak * gw.gttn[i, k]
                end
            end
        end
        if !hessian
            _foreach_sector(blocks) do s
                blk = blocks[s]
                isempty(blk.x_index) && return
                w = ws.works[s]
                inp = gw.inputs[s]
                for k in 1:_n_eval(inp)
                    _load_primal!(w, blk, inp, k)
                    _load_xbar!(w, gw, blk, inp, k)
                    _resp_adjoint!(w, blk, inp, k)
                end
            end
            continue
        end
        _group_hessian!(ws, gw, lin, g, a, weights[gi], H, crosses)
    end

    # Chain the Z cotangents to θ_s and add the Brune barrier:
    # ψ_s(θ) = Re⟨Z̄, Z(θ)⟩ - w_B log det N_s. The smoothness penalty depends only on
    # the background entries (R0, r1), so its derivatives run over those entries only.
    grad = zeros(n)
    # Each sector writes only its own entries of `grad`; the Hessian path adds to shared
    # entries of `H` and runs on one thread.
    function chain_sector!(s)
        blk = blocks[s]
        isempty(blk.x_index) && return
        w = ws.works[s]
        if hessian
            h = w.hess
            _batch_flush!(h)
            H[blk.x_index, blk.x_index] .+= h.P .+ transpose(h.P)
            cw = crosses[s]
            _cross_flush!(cw)
            H[blk.x_index, :] .+= cw.C
            H[:, blk.x_index] .+= transpose(cw.C)
        end
        zb = vcat(vec(real.(w.Mbar)), vec(real.(w.Nbar)), vec(real.(w.gbar)), vec(real.(w.r0bar)), real.(w.r1bar))
        function ψ(θ)
            sector = _sector_with(params.sectors[s], blk.local_index, θ)
            acc = sum(zb .* _z_flat(_sector_z(spec, s, sector)))
            if use_brune && sector.observed
                acc -= brune_weight * _sector_brune_log_det(spec, spec.sectors[s], sector)
            end
            return acc
        end
        θ0 = xf[blk.x_index]
        if hessian
            gψ, Hψ = _fixed_hessian(ψ, θ0)
            grad[blk.x_index] .+= gψ
            H[blk.x_index, blk.x_index] .+= Hψ
        else
            grad[blk.x_index] .+= _fixed_gradient(ψ, θ0)
        end

        own = [i for (i, sm) in enumerate(p.smoothness_specs) if sm.sector_index == s]
        isempty(own) && return
        first_bg = blk.n_lvl + blk.n_ch * blk.n_lvl
        bg = findall(>(first_bg), blk.local_index)
        isempty(bg) && return
        bg_x = blk.x_index[bg]
        gs, Hs = _smoothness_derivatives(
            spec, params.sectors[s], s, blk.local_index[bg], p.smoothness_specs[own], p.smoothness_arrays[own], smoothness_weight;
            hessian = hessian,
        )
        grad[bg_x] .+= gs
        hessian && (H[bg_x, bg_x] .+= Hs)
        return nothing
    end
    hessian ? foreach(chain_sector!, eachindex(blocks)) : _foreach_sector(chain_sector!, blocks)
    hessian || return (value = value, valid = true, chi2 = chi2_value, gradient = grad, hessian = nothing)
    H .= 0.5 .* (H .+ transpose(H))
    return (value = value, valid = true, chi2 = chi2_value, gradient = grad, hessian = H)
end

# The Hessian terms of one data group: the adjoint and the response tangents at every
# node, the Gauss-Newton term 2 J_wᵀ J_w, the cross-sector bilinear term and the
# second-order response term (in the sector batches).
function _group_hessian!(ws::_DerivWorkspace, gw::_GroupWork, lin::_Linearized, g::_Group, a, wts, H, crosses)
    blocks = ws.blocks
    n = size(H, 1)
    n_pair = length(lin.pair_node)
    δE = zeros(ComplexF64, n_pair, n)
    Dt = [zeros(ComplexF64, length(blk.used_tr), length(blk.x_index)) for blk in blocks]
    Dtt = [zeros(ComplexF64, length(blk.used_tr), length(blk.x_index)) for blk in blocks]
    # Evaluations of each node, for each sector (the order is the same in all sectors).
    n_node = _node_count(lin.nodes)
    evals = [Int[] for _ in 1:n_node]
    inp1 = gw.inputs[1]
    for k in 1:_n_eval(inp1)
        push!(evals[inp1.node[k]], k)
    end
    eps_here = unique(lin.col_ep)
    Y = Dict(ep => zeros(ComplexF64, length(ws.nuc[ep]), n) for ep in eps_here)
    Gm = Dict(ep => zeros(ComplexF64, length(ws.nuc[ep]), length(ws.nuc[ep])) for ep in eps_here)
    has_ep = Dict(ep => false for ep in eps_here)

    for nd in 1:n_node
        for (s, blk) in enumerate(blocks)
            isempty(blk.x_index) && continue
            w = ws.works[s]
            h = w.hess
            inp = gw.inputs[s]
            C = blk.n_ch
            for k in evals[nd]
                _resp_primal!(w, blk, inp, k)
                _load_xbar!(w, gw, blk, inp, k)
                _resp_adjoint!(w, blk, inp, k)
                _resp_tangents!(w, h, blk, inp, k)
                target = inp.target[k]
                @inbounds for a_ in 1:h.n_s, j in 1:C, r in eachindex(blk.in_ch)
                    v = inp.κ[r, j, k] * h.Xd[r, a_, j]
                    u = (r - 1) * C + j
                    target != 2 && (Dt[s][u, a_] = v)
                    target != 1 && (Dtt[s][u, a_] = conj(v))
                end
            end
        end

        # Rows of δE = ∂E_p/∂θ for the pairs at this node, and the matrices
        # G = Σ_p a_p geom_p N_p of each exit pair.
        for ep in eps_here
            fill!(Gm[ep], 0)
            has_ep[ep] = false
        end
        for k in lin.node_pairs[nd]
            c = lin.pair_col[k]
            ep = lin.col_ep[c]
            rows = ws.ep_rows[ep]
            for (s, blk) in enumerate(blocks)
                isempty(blk.x_index) && continue
                u, pos = rows[s]
                isempty(u) && continue
                @inbounds for (a_, x) in enumerate(blk.x_index)
                    acc = zero(ComplexF64)
                    for (uu, pp) in zip(u, pos)
                        acc += gw.gtn[pp, k] * Dt[s][uu, a_] + gw.gttn[pp, k] * Dtt[s][uu, a_]
                    end
                    δE[k, x] = acc
                end
            end
            Gm[ep] .+= (a[k] * lin.geom[k]) .* lin.tables[c].nuclear
            has_ep[ep] = true
        end

        # The bilinear term Σ_p a_p geom_p (∂t)ᵀ N_p (∂t̃), by blocks of sectors:
        # Y = G Dtt, then Re Dtᵀ Y for the rows of each sector.
        for ep in eps_here
            has_ep[ep] || continue
            G = Gm[ep]
            Ye = Y[ep]
            rows = ws.ep_rows[ep]
            for (s, blk) in enumerate(blocks)
                u, pos = rows[s]
                (isempty(blk.x_index) || isempty(u)) && continue
                mul!(view(Ye, :, blk.x_index), view(G, :, pos), view(Dtt[s], u, :))
            end
            for (s, blk) in enumerate(blocks)
                u, pos = rows[s]
                (isempty(blk.x_index) || isempty(u)) && continue
                cw = crosses[s]
                m = length(u)
                size(cw.Ub, 1) - cw.n_batch < 2m && _cross_flush!(cw)
                k0 = cw.n_batch
                @inbounds for a_ in axes(cw.Ub, 2), (q, uu) in enumerate(u)
                    d = Dt[s][uu, a_]
                    cw.Ub[k0 + q, a_] = real(d)
                    cw.Ub[k0 + m + q, a_] = imag(d)
                end
                @inbounds for col in 1:n, (q, pp) in enumerate(pos)
                    yv = Ye[pp, col]
                    cw.Vb[k0 + q, col] = real(yv)
                    cw.Vb[k0 + m + q, col] = -imag(yv)
                end
                cw.n_batch = k0 + 2m
            end
        end
    end
    Jw = _op_apply_mat(lin.A, δE) ./ g.sigma
    mul!(H, transpose(Jw), Jw, 2.0, true)
    return H
end
