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

# The free parameters of one sector: their positions in x, in the sector's own flat
# block, and the sector's range of transitions.
struct _SectorBlock
    x_index::Vector{Int}
    local_index::Vector{Int}
    tr_range::UnitRange{Int}
    n_ch::Int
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
        push!(blocks, _SectorBlock(x_index, local_index, tr_range, n_ch))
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

struct _ComplexNodes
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

struct _Linearized{N}
    nodes::N
    pair_node::Vector{Int}
    pair_col::Vector{Int}
    tables::Vector{Union{_AngularTables, _WindowTables}}
    col_ep::Vector{Int}
    geom::Vector{ComplexF64}
    r::Vector{ComplexF64}
    u::Matrix{ComplexF64}   # (n_inter, n_pair)
    v::Matrix{ComplexF64}
    A::SparseMatrixCSC{ComplexF64, Int}   # (n_out, n_pair)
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

# An analytic-fold group: nodes on the circles and at the remainder nodes.
function _linearize_fold(spec::ProblemSpec, params::Params{Float64}, fold::AnalyticFold, exit_pair::Int)
    bstate = _build_broadened_state(spec, params, fold)
    geo = _fold_geometry(spec, bstate, fold)
    n_cpts = length(geo.dz)
    n_e = length(geo.energies)
    coulomb = [_eval_coulomb_single(fold, z, r) for (z, r) in zip(geo.energies, geo.ref_reals)]
    entrance = spec.pairs[1]
    k_in = ComplexF64[sqrt(2.0 * entrance.reduced_mass_mev * z) / HBAR_C_MEV_FM for z in geo.energies]
    η_in = ComplexF64[
        entrance.charge_product == 0 ? 0.0 + 0.0im :
            FINE_STRUCTURE_CONSTANT * entrance.charge_product * entrance.reduced_mass_mev / (HBAR_C_MEV_FM * k)
            for k in k_in
    ]
    nodes = _ComplexNodes(
        geo.energies,
        coulomb,
        [conj.(c.shift) for c in coulomb],
        [conj.(c.penetrability) for c in coulomb],
        bstate.half_widths,
        bstate.delta_m,
        k_in,
        η_in,
    )

    θ = fold.theta_deg
    n_theta = length(θ)
    ep_slices = isempty(fold.exit_pairs) ? [(exit_pair, 1:n_theta)] : collect(zip(fold.exit_pairs, fold.exit_angle_slices))
    tables = Vector{Union{_AngularTables, _WindowTables}}(undef, n_theta)
    col_ep = Vector{Int}(undef, n_theta)
    for (ep, sl) in ep_slices, k in sl
        tables[k] = fold.windowed ? _window_tables(spec, θ[k], fold.half_width_deg[k], ep) : _angular_tables(spec, θ[k], ep)
        col_ep[k] = ep
    end
    pair_node = Int[e for j in 1:n_theta for e in 1:n_e]
    pair_col = Int[j for j in 1:n_theta for e in 1:n_e]

    # Rows before the Gauss-Hermite reduction: on the column θ_q of row q,
    # coefficient fold_weights[q, k] on Re E(node k) and
    # 2 dz_c (kernel[q, c] - Σ_k fold_weights[q, k] cauchy[k, c]) on Re E(circle c).
    fw = fold.fold_weights
    n_q = size(fw, 1)
    circle_coeff = n_cpts == 0 ? zeros(ComplexF64, n_q, 0) : 2.0 .* (geo.kernel .- fw * geo.cauchy) .* transpose(geo.dz)
    n_pt, n_herm = size(fold.node_weight)
    rows = Int[]
    cols = Int[]
    vals = ComplexF64[]
    for i in 1:n_pt, h in 1:n_herm
        q = (i - 1) * n_herm + h
        w = fold.node_weight[i, h]
        w == 0.0 && continue
        base = (fold.angle_index[q] - 1) * n_e
        for c in 1:n_cpts
            push!(rows, i)
            push!(cols, base + c)
            push!(vals, w * circle_coeff[q, c])
        end
        for k in 1:size(fw, 2)
            push!(rows, i)
            push!(cols, base + n_cpts + k)
            push!(vals, w * fw[q, k])
        end
    end
    A = sparse(rows, cols, _unit_scale(:barn) .* vals, n_pt, n_e * n_theta)
    return _attach_form_terms(spec, nodes, pair_node, pair_col, tables, col_ep, A)
end

function _linearize(p::Problem, params::Params{Float64}, g::_Group)
    g.fold isa AnalyticFold && return _linearize_fold(p.spec, params, g.fold, g.exit_pair)
    return _linearize_real(p.spec, g)
end

# --------------------------------------------------------------------------
# Forms and their first derivatives
# --------------------------------------------------------------------------

# E_p at every pair, from t and t̃ (n_tr x n_node).
function _pair_forms(spec::ProblemSpec, lin::_Linearized, t::AbstractMatrix, tt::AbstractMatrix)
    inter_idx = _interference_transitions(spec)
    nuc = [_nuclear_transitions(spec, ep) for ep in lin.col_ep]
    E = Vector{ComplexF64}(undef, length(lin.pair_node))
    for k in eachindex(E)
        n, c = lin.pair_node[k], lin.pair_col[k]
        idx = nuc[c]
        N = lin.tables[c].nuclear
        tn = view(t, idx, n)
        ttn = view(tt, idx, n)
        bil = transpose(tn) * (N * ttn)
        lin_t = zero(ComplexF64)
        for (m, i) in enumerate(inter_idx)
            lin_t += lin.u[m, k] * tt[i, n] - lin.v[m, k] * t[i, n]
        end
        E[k] = lin.geom[k] * (bil + lin.r[k] - lin_t / 2im)
    end
    return E
end

# ∂E_p/∂t and ∂E_p/∂t̃ for every pair p, as dense (n_tr x n_pair) matrices.
function _pair_form_gradients(spec::ProblemSpec, lin::_Linearized, t::AbstractMatrix, tt::AbstractMatrix)
    inter_idx = _interference_transitions(spec)
    n_tr = size(t, 1)
    gt = zeros(ComplexF64, n_tr, length(lin.pair_node))
    gtt = zeros(ComplexF64, n_tr, length(lin.pair_node))
    for k in eachindex(lin.pair_node)
        n, c = lin.pair_node[k], lin.pair_col[k]
        idx = _nuclear_transitions(spec, lin.col_ep[c])
        N = lin.tables[c].nuclear
        geom = lin.geom[k]
        gt[idx, k] .+= geom .* (N * view(tt, idx, n))
        gtt[idx, k] .+= geom .* (transpose(N) * view(t, idx, n))
        for (m, i) in enumerate(inter_idx)
            gt[i, k] += geom * lin.v[m, k] / 2im
            gtt[i, k] -= geom * lin.u[m, k] / 2im
        end
    end
    return gt, gtt
end

# --------------------------------------------------------------------------
# Derivatives
# --------------------------------------------------------------------------

"""
    _sector_derivatives(p, x; brune_weight, smoothness_weight, hessian=true)

Return `(value, valid, chi2, gradient, hessian)` of the fit objective `_objective` at
`x`, with sector-factored analytic derivatives. `hessian` is `nothing` when
`hessian=false`. When `x` is outside the domain (`valid` is `false`), the function does
not evaluate the forward model: `value` is `Inf`, `chi2` is `NaN` and the derivatives
are `nothing`.
"""
function _sector_derivatives(
        p::Problem, x::AbstractVector{<:Real};
        brune_weight::Real, smoothness_weight::Real, hessian::Bool = true,
    )
    _require_values(p)
    spec = p.spec
    params = params_at(p, Vector{Float64}(x))
    blocks = _sector_blocks(p)
    n = n_free(p)
    n_tr = length(spec.transitions)
    n_sec = length(blocks)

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

    zs = [_sector_z(spec, s, params.sectors[s]) for s in 1:n_sec]
    lins = [_linearize(p, params, g) for g in p.groups]
    consts = [[_sector_const(spec, s, params.sectors[s], lin.nodes) for s in 1:n_sec] for lin in lins]

    # Primal t and t̃ at every node, then the outputs and the residuals.
    ts = Matrix{ComplexF64}[]
    tts = Matrix{ComplexF64}[]
    chi2_value = 0.0
    weights = Vector{Vector{Float64}}(undef, length(lins))
    for (gi, (lin, g)) in enumerate(zip(lins, p.groups))
        n_node = _node_count(lin.nodes)
        t = Matrix{ComplexF64}(undef, n_tr, n_node)
        tt = similar(t)
        for nd in 1:n_node, (s, blk) in enumerate(blocks)
            for inp in _eval_inputs(spec, s, blk, lin.nodes, nd)
                v = _rowmajor(inp.c .+ inp.κ .* _resp_primal(zs[s], consts[gi][s], inp).X)
                if inp.target === :both
                    t[blk.tr_range, nd] = v
                    tt[blk.tr_range, nd] = conj.(v)
                elseif inp.target === :t
                    t[blk.tr_range, nd] = v
                else
                    tt[blk.tr_range, nd] = conj.(v)
                end
            end
        end
        push!(ts, t)
        push!(tts, tt)
        σ = real.(lin.A * _pair_forms(spec, lin, t, tt))
        r = (σ .- g.values) ./ g.sigma
        chi2_value += sum(abs2, r)
        weights[gi] = 2.0 .* r ./ g.sigma
    end
    value = chi2_value + value_pen

    # Z tangents of each sector (cheap: no nodes).
    dzs = Vector{Any}(nothing, n_sec)
    if hessian
        for (s, blk) in enumerate(blocks)
            isempty(blk.x_index) && continue
            zf = θ -> _z_flat(_sector_z(spec, s, _sector_with(params.sectors[s], blk.local_index, θ)))
            dzs[s] = _z_tangents(ForwardDiff.jacobian(zf, x[blk.x_index]), blk.n_ch, size(zs[s].g, 2))
        end
    end

    zbars = [
        _SectorZ{ComplexF64}(zeros(ComplexF64, size(z.M)), zeros(ComplexF64, size(z.N)), zeros(ComplexF64, size(z.g)), zeros(ComplexF64, size(z.r0)), zeros(ComplexF64, length(z.r1)))
            for z in zs
    ]
    H = hessian ? zeros(n, n) : nothing
    cross = hessian ? zeros(ComplexF64, n, n) : nothing

    for (gi, (lin, g)) in enumerate(zip(lins, p.groups))
        a = transpose(lin.A) * weights[gi]
        gt, gtt = _pair_form_gradients(spec, lin, ts[gi], tts[gi])
        n_node = _node_count(lin.nodes)
        tbar = zeros(ComplexF64, n_tr, n_node)
        ttbar = zeros(ComplexF64, n_tr, n_node)
        for (k, nd) in enumerate(lin.pair_node)
            tbar[:, nd] .+= a[k] .* view(gt, :, k)
            ttbar[:, nd] .+= a[k] .* view(gtt, :, k)
        end
        δE = hessian ? zeros(ComplexF64, length(lin.pair_node), n) : nothing
        nuc_by_ep = Dict(ep => _nuclear_transitions(spec, ep) for ep in unique(lin.col_ep))
        # For each exit pair and sector: rows of the sector block (`loc`) that are
        # nuclear transitions, and their positions in the nuclear list (`at`).
        rows_by_ep = Dict(
            ep => [
                begin
                    pos = Dict(tr => i for (i, tr) in enumerate(nuc))
                    loc = Int[l for (l, tr) in enumerate(blk.tr_range) if haskey(pos, tr)]
                    (loc, Int[pos[blk.tr_range[l]] for l in loc])
                end
                    for blk in blocks
            ]
                for (ep, nuc) in nuc_by_ep
        )
        Dt = [zeros(ComplexF64, length(blk.tr_range), length(blk.x_index)) for blk in blocks]
        Dtt = [zeros(ComplexF64, length(blk.tr_range), length(blk.x_index)) for blk in blocks]
        for nd in 1:n_node
            for (s, blk) in enumerate(blocks)
                isempty(blk.x_index) && continue
                tb = view(tbar, blk.tr_range, nd)
                ttb = view(ttbar, blk.tr_range, nd)
                for inp in _eval_inputs(spec, s, blk, lin.nodes, nd)
                    r = _resp_primal(zs[s], consts[gi][s], inp)
                    Xbar = _response_cotangent(inp, tb, ttb, blk.n_ch)
                    adj = _resp_adjoint!(zbars[s], zs[s], consts[gi][s], inp, r, Xbar)
                    hessian || continue
                    Xdot, Hs = _resp_tangents(zs[s], consts[gi][s], inp, r, dzs[s], adj, Xbar)
                    H[blk.x_index, blk.x_index] .+= Hs
                    for col in axes(Xdot, 3)
                        v = _rowmajor(inp.κ .* view(Xdot, :, :, col))
                        if inp.target === :both
                            Dt[s][:, col] = v
                            Dtt[s][:, col] = conj.(v)
                        elseif inp.target === :t
                            Dt[s][:, col] = v
                        else
                            Dtt[s][:, col] = conj.(v)
                        end
                    end
                end
            end
            hessian || continue

            # Rows of δE = ∂E_p/∂θ for the pairs at this node.
            for k in lin.node_pairs[nd], (s, blk) in enumerate(blocks)
                isempty(blk.x_index) && continue
                δE[k, blk.x_index] = transpose(view(gt, blk.tr_range, k)) * Dt[s] .+ transpose(view(gtt, blk.tr_range, k)) * Dtt[s]
            end

            # The bilinear term Σ_p a_p geom_p (∂t)ᵀ N_p (∂t̃), by blocks of sectors.
            for (ep, nuc) in nuc_by_ep
                G = zeros(ComplexF64, length(nuc), length(nuc))
                for k in lin.node_pairs[nd]
                    lin.col_ep[lin.pair_col[k]] == ep || continue
                    G .+= (a[k] * lin.geom[k]) .* lin.tables[lin.pair_col[k]].nuclear
                end
                iszero(G) && continue
                Y = zeros(ComplexF64, length(nuc), n)
                rows_of = rows_by_ep[ep]
                for (s, blk) in enumerate(blocks)
                    loc, at = rows_of[s]
                    (isempty(blk.x_index) || isempty(loc)) && continue
                    Y[:, blk.x_index] = G[:, at] * Dtt[s][loc, :]
                end
                for (s, blk) in enumerate(blocks)
                    loc, at = rows_of[s]
                    (isempty(blk.x_index) || isempty(loc)) && continue
                    cross[blk.x_index, :] .+= transpose(Dt[s][loc, :]) * Y[at, :]
                end
            end
        end
        if hessian
            Jw = real.(lin.A * δE) ./ g.sigma
            H .+= 2.0 .* (transpose(Jw) * Jw)
        end
    end

    # Chain the Z cotangents to θ_s and add the Brune barrier:
    # ψ_s(θ) = Re⟨Z̄, Z(θ)⟩ - w_B log det N_s. The smoothness penalty depends only on
    # the background entries (R0, r1), so its derivatives run over those entries only.
    grad = zeros(n)
    for (s, blk) in enumerate(blocks)
        isempty(blk.x_index) && continue
        zb = real.(_z_flat(zbars[s]))
        function ψ(θ)
            sector = _sector_with(params.sectors[s], blk.local_index, θ)
            acc = sum(zb .* _z_flat(_sector_z(spec, s, sector)))
            if use_brune && sector.observed
                acc -= brune_weight * _sector_brune_log_det(spec, spec.sectors[s], sector)
            end
            return acc
        end
        θ0 = x[blk.x_index]
        if hessian
            result = DiffResults.HessianResult(θ0)
            result = ForwardDiff.hessian!(result, ψ, θ0)
            grad[blk.x_index] .+= DiffResults.gradient(result)
            H[blk.x_index, blk.x_index] .+= DiffResults.hessian(result)
        else
            grad[blk.x_index] .+= ForwardDiff.gradient(ψ, θ0)
        end

        own = [i for (i, sm) in enumerate(p.smoothness_specs) if sm.sector_index == s]
        isempty(own) && continue
        n_lvl = length(params.sectors[s].energies_mev)
        first_bg = n_lvl + blk.n_ch * n_lvl
        bg = findall(>(first_bg), blk.local_index)
        isempty(bg) && continue
        bg_local = blk.local_index[bg]
        bg_x = blk.x_index[bg]
        function penalty(θ)
            sector = _sector_with(params.sectors[s], bg_local, θ)
            pen, _ = background_smoothness_penalty(
                spec, _params_with_sector(params, s, sector), p.smoothness_specs[own], p.smoothness_arrays[own], smoothness_weight
            )
            return pen
        end
        θb = x[bg_x]
        if hessian
            result = DiffResults.HessianResult(θb)
            result = ForwardDiff.hessian!(result, penalty, θb)
            grad[bg_x] .+= DiffResults.gradient(result)
            H[bg_x, bg_x] .+= DiffResults.hessian(result)
        else
            grad[bg_x] .+= ForwardDiff.gradient(penalty, θb)
        end
    end
    hessian || return (value = value, valid = true, chi2 = chi2_value, gradient = grad, hessian = nothing)
    H .+= real.(cross .+ transpose(cross))
    H .= 0.5 .* (H .+ transpose(H))
    return (value = value, valid = true, chi2 = chi2_value, gradient = grad, hessian = H)
end
