# ============================================================
# Recurrence groups (esm-spec §4.3.1.2) — the stacked reduction
# ============================================================
#
# A recurrence GROUP is several array observeds, each defined by a `faq` over one
# shared cell frame, that read one another — and themselves — only at strictly
# earlier positions along one shared axis. §4.3.1.2 defines its value by a
# reduction: the group is the single §4.3.1.1 recurrence of the members STACKED on
# a trailing member axis `m ∈ 1…M` (members in within-cell order), whose cell body at
# `m = p` is member `p`'s cell body with every `index(V_q, i…)` read of a member
# rewritten to `index(S, i…, q)`; then `V_p[k…] = S[k…, p]`.
#
# `_stack_recurrence_groups` performs that rewrite on the MODEL before anything is
# built, so every route that fills an observed buffer — the per-call fill levels
# and the observed program behind `observed_field` and the inline-test runner —
# sweeps a group through the ONE recurrence implementation they already share
# (recurrence_sweep.jl; CONFORMANCE_SPEC §5.19.3b). Nothing downstream knows a
# group exists, except that `_recurrence_axis` admits a constant index on the
# member axis (`RECURRENCE_MEMBER_SYM`) and nowhere else.
#
# A member's cell body is its `faq` restricted to one cell (§4.3.1.1 point 2):
# the body itself, or — when the member contracts, filters or joins — a scalar
# `faq` over what is left, which the sweep's term resolves like any nested scalar
# reduction. The stacked `faq` and the slices therefore range over the frame axes
# alone; a member's contracted ranges stay inside its own body.

# GROUP TEMPORARIES (ESS_RECURRENCE_GROUP_TEMPORARIES=1, read at build; off by
# default). A member that no equation outside its own group reads is only ever
# needed while its cell is being computed — the 4 x 4 block elimination of a
# radiative-transfer column has 40 such members out of 72 (the matrix and the
# intermediate statements of its inverse), 60 of 80 once the right-hand-side
# group is fused into it (below). With the switch on such a member gets NO array of its own: its slice
# equation and its variable are left out of the stacked model, so nothing can
# read it (a request for it fails by name rather than returning stale numbers),
# and the sweep, which holds every member's value of the cell in a local, does
# not store it unless the group itself reads it at an earlier position
# (`_try_codegen_recurrence`). The values of every other array are unchanged.
# Only equations are analysed for readers: a model with events, tests, analyses,
# initialization equations or subsystems keeps every member.
_group_temporaries_enabled() = get(ENV, "ESS_RECURRENCE_GROUP_TEMPORARIES", "") == "1"

_group_has(x) = !(x === nothing || ((x isa AbstractVector || x isa AbstractDict) && isempty(x)))

# GROUP FUSION (ESS_RECURRENCE_GROUP_FUSE=1, read at build; off by default). Two
# groups over the same cell frame that both step back along the same axis, where
# group B reads group A only at the cell being written and A does not read B,
# are swept as ONE stacked recurrence: the members of both in within-cell order.
# Every cell's value is the expression it was, from the same inputs; what changes
# is that the lane is walked once instead of twice, and that A's members B reads
# are then read inside the group (so, with the temporaries switch, need no array).
# A group's signature is taken from its members' defining `faq`s; anything this
# does not recognise leaves the groups as they are.
_group_fuse_enabled() = get(ENV, "ESS_RECURRENCE_GROUP_FUSE", "") == "1"

# A subscript: 0 when it is the bare frame symbol `s`, the lag k > 0 when it is
# `s - k`, -1 otherwise.
function _group_sub_lag(a::ASTExpr, s::String)
    a isa VarExpr && return a.name == s ? 0 : -1
    (a isa OpExpr && a.op == "-" && length(a.args) == 2 && a.args[1] isa VarExpr && (a.args[1]::VarExpr).name == s) || return -1
    k = a.args[2]
    v = k isa IntExpr ? Float64(k.value) : (k isa NumExpr ? Float64(k.value) : NaN)
    return (isinteger(v) && v > 0) ? Int(v) : -1
end

# How `body` reads the arrays `names` over the frame `idx`: (same-cell reads only?, the axes it steps back along,
# everything recognised?).
function _group_read_shape(body::ASTExpr, names, idx::Vector{String})
    nidx = 0
    nvar = 0
    axes = Set{Int}()
    lagged = false
    ok = true
    foreach_subexpr_once(body) do x
        if x isa VarExpr
            x.name in names && (nvar += 1)
        elseif x isa OpExpr && x.op == "index" && !isempty(x.args) && x.args[1] isa VarExpr &&
                (x.args[1]::VarExpr).name in names
            nidx += 1
            if length(x.args) != length(idx) + 1
                ok = false
            else
                for d in eachindex(idx)
                    k = _group_sub_lag(x.args[d + 1], idx[d])
                    k < 0 && (ok = false)
                    k > 0 && (lagged = true; push!(axes, d))
                end
            end
        end
        nothing
    end
    # `foreach_subexpr_once` visits a shared node once, so a name can be counted
    # fewer times than it is read but never more often than its `index` nodes
    # unless it also stands bare somewhere.
    nvar > nidx && (ok = false)
    return (; reads = nidx > 0 || nvar > 0, same_cell = !lagged, axes, ok)
end

function _fuse_recurrence_groups(groups::Vector{Set{String}}, model::Model, isets::AbstractDict)
    defs = observed_definitions(model)
    frame = Dict{String, Any}()         # member => (idx names, ranges signature, cell body), or nothing
    for g in groups, m in g
        rhs = get(defs, m, nothing)
        frame[m] = if rhs isa OpExpr && rhs.op == "faq" && rhs.output_idx !== nothing &&
                !isempty(rhs.output_idx) && rhs.expr_body !== nothing
            idx = String[string(s) for s in rhs.output_idx]
            rng = rhs.ranges === nothing ? Dict{String, Any}() : rhs.ranges
            (idx, Any[_group_frame_range(get(rng, s, nothing), isets) for s in idx], _cell_restricted_body(rhs, idx))
        else
            nothing
        end
    end
    # A group's signature: the common frame and the one axis its members step back along.
    function signature(g)
        ms = sort!(collect(g))
        any(m -> frame[m] === nothing, ms) && return nothing
        idx, sig, _ = frame[ms[1]]
        all(m -> frame[m][1] == idx && frame[m][2] == sig, ms) || return nothing
        axes = Set{Int}()
        for m in ms
            r = _group_read_shape(frame[m][3], g, idx)
            r.ok || return nothing
            union!(axes, r.axes)
        end
        length(axes) == 1 || return nothing
        return (idx, sig, first(axes))
    end
    out = Set{String}[copy(g) for g in groups]
    changed = true
    while changed
        changed = false
        for i in eachindex(out), j in eachindex(out)
            i == j && continue
            A, B = out[i], out[j]
            sa = signature(A)
            sb = signature(B)
            (sa !== nothing && sb !== nothing && sa == sb) || continue
            idx = sa[1]
            b_reads_a = false
            fine = true
            for m in B
                r = _group_read_shape(frame[m][3], A, idx)
                r.reads || continue
                b_reads_a = true
                (r.ok && r.same_cell) || (fine = false)
            end
            (b_reads_a && fine) || continue
            any(m -> _group_read_shape(frame[m][3], B, idx).reads, A) && continue
            union!(A, B)
            deleteat!(out, j)
            changed = true
            break
        end
    end
    return out
end

# The stacked model, or `nothing` when `model` has no recurrence group (every
# document that does not use the construct pays one classification pass). The
# third value maps each stacked array's name to its members' temporary flags
# (empty with the switch off).
function _stack_recurrence_groups(model::Model, index_sets::AbstractDict)
    groups = recurrence_groups(model)
    isempty(groups) && return nothing
    variables = OrderedDict{String, ModelVariable}(model.variables)
    equations = Equation[eq for eq in model.equations]
    isets = Dict{String, IndexSet}(String(k) => v for (k, v) in index_sets)
    temps = Dict{String, Vector{Bool}}()
    allow = _group_temporaries_enabled() && !_group_has(model.discrete_events) &&
        !_group_has(model.continuous_events) && !_group_has(model.subsystems) &&
        !_group_has(model.tests) && !_group_has(model.analyses) &&
        !_group_has(model.initialization_equations)
    _group_fuse_enabled() && length(groups) > 1 && (groups = _fuse_recurrence_groups(groups, model, isets))
    for g in groups
        _stack_one_group!(variables, equations, isets, g, allow ? temps : nothing)
    end
    stacked = Model(
        variables, equations, model.discrete_events, model.continuous_events,
        model.subsystems;
        tolerance = model.tolerance, tests = model.tests, analyses = model.analyses,
        initialization_equations = model.initialization_equations,
        guesses = model.guesses, system_kind = model.system_kind,
        reference = model.reference
    )
    return stacked, isets, temps
end

_group_refuse(msg) = throw(TreeWalkError("E_TREEWALK_UNSUPPORTED_RECURRENCE", msg))

function _stack_one_group!(
        variables::OrderedDict{String, ModelVariable},
        equations::Vector{Equation},
        isets::Dict{String, IndexSet},
        group::Set{String},
        temps::Union{Nothing, Dict{String, Vector{Bool}}} = nothing
    )
    # Members in equation order first; the within-cell order below then puts
    # them in the order §4.3.1.2 fixes for the member axis. A member is defined
    # either bare, `V ~ faq{output_idx: k…, …}`, or in the indexed-`faq` LHS form
    # `faq{expr: index(V, k…)} ~ body`.
    members = String[]
    eq_idx = Int[]
    for (i, eq) in enumerate(equations)
        t = _recurrence_lhs_target(eq.lhs)
        t === nothing && continue
        name = t[1]
        (name in group && !(name in members)) || continue
        push!(members, name)
        push!(eq_idx, i)
    end
    length(members) == length(group) || _group_refuse(
        "the recurrence group $(sort!(collect(group))) has a member with no defining " *
            "`faq` equation (esm-spec §4.3.1.2)"
    )
    frames = map(zip(members, eq_idx)) do (m, i)
        eq = equations[i]
        unsupported() = _group_refuse(
            "'$m' is a member of a recurrence group but its definition is not one `faq` " *
                "over its cell frame (esm-spec §4.3.1.2)"
        )
        if eq.lhs isa VarExpr
            rhs = eq.rhs
            (
                rhs isa OpExpr && rhs.op == "faq" && rhs.output_idx !== nothing &&
                    !isempty(rhs.output_idx) && rhs.expr_body !== nothing
            ) || unsupported()
            idx = String[string(s) for s in rhs.output_idx]
            ranges = rhs.ranges === nothing ? Dict{String, Any}() : rhs.ranges
            (idx, ranges, _cell_restricted_body(rhs, idx))
        else
            lhs = eq.lhs::OpExpr
            (lhs.output_idx !== nothing && !isempty(lhs.output_idx)) || unsupported()
            idx = String[string(s) for s in lhs.output_idx]
            ranges = lhs.ranges === nothing ? Dict{String, Any}() : lhs.ranges
            # The RHS is the body itself, or — as the indexed-LHS form is usually
            # written — a `faq` over the same frame, restricted to the cell.
            rhs = eq.rhs
            body = if rhs isa OpExpr && rhs.op == "faq" && rhs.output_idx !== nothing &&
                    String[string(s) for s in rhs.output_idx] == idx && rhs.expr_body !== nothing
                _cell_restricted_body(rhs, idx)
            else
                rhs
            end
            (idx, ranges, body)
        end
    end
    # The order §4.3.1.2 fixes for the member axis: a member another reads at
    # the cell being written comes before it (rule 1), ties in equation order.
    idx0 = frames[1][1]
    same_cell(i, j) = _reads_same_cell(frames[i][3], members[j], idx0)
    n = length(members)
    order = Int[]
    while length(order) < n
        nxt = findfirst(
            i -> !(i in order) &&
                all(j -> j == i || !same_cell(i, j) || j in order, 1:n), 1:n
        )
        nxt === nothing && throw(
            TreeWalkError(
                ERROR_CODES.RECURRENCE_NOT_WELLFOUNDED,
                "the members of the recurrence group $(members) read one another at the cell " *
                    "being written in a cycle (esm-spec §4.3.1.2 rule 1)"
            )
        )
        push!(order, nxt)
    end
    first_eq = minimum(eq_idx)
    members = members[order]
    eq_idx = eq_idx[order]
    frames = frames[order]
    idx_names, ranges, _ = frames[1]
    # Each frame axis's range as the validator resolves it (recurrence.jl,
    # `_recurrence_symbol_bounds`), so `{from: lev}` and `[1, 4]` over a 4-element
    # `lev` are one frame here exactly as at validation.
    frame_sig(idx, rng) = Any[_group_frame_range(get(rng, s, nothing), isets) for s in idx]
    sig1 = frame_sig(idx_names, ranges)
    for (m, (idx, rng, _)) in zip(members[2:end], frames[2:end])
        (idx == idx_names && frame_sig(idx, rng) == sig1) ||
            throw(
            TreeWalkError(
                ERROR_CODES.RECURRENCE_GROUP_AXIS_MISMATCH,
                "'$m' and '$(members[1])' form a recurrence group but do not sweep the same " *
                    "cell frame (esm-spec §4.3.1.2)"
            )
        )
    end
    RECURRENCE_MEMBER_SYM in idx_names && _group_refuse(
        "'$RECURRENCE_MEMBER_SYM' is reserved for the member axis of a recurrence group"
    )
    decl = variables[members[1]]
    for m in members[2:end]
        variables[m].shape == decl.shape || throw(
            TreeWalkError(
                ERROR_CODES.RECURRENCE_GROUP_AXIS_MISMATCH,
                "'$m' and '$(members[1])' form a recurrence group but are declared over " *
                    "different shapes (esm-spec §4.3.1.2)"
            )
        )
        variables[m].element_type == decl.element_type || _group_refuse(
            "the members '$m' and '$(members[1])' of a recurrence group declare different " *
                "`element_type`s; this binding sweeps a group at one working precision"
        )
    end

    stacked = "__esm_recurrence_group__" * join(members, "__")
    while haskey(variables, stacked) || haskey(isets, stacked * "__members")
        stacked *= "_"
    end
    member_set = stacked * "__members"
    M = length(members)

    function stack_reads(e::ASTExpr)
        if e isa VarExpr && e.name in members
            throw(
                TreeWalkError(
                    ERROR_CODES.RECURRENCE_NOT_WELLFOUNDED,
                    "'$(e.name)' is read bare inside its recurrence group (esm-spec §4.3.1.2)"
                )
            )
        end
        e isa OpExpr || return e
        if e.op == "index" && !isempty(e.args) && e.args[1] isa VarExpr &&
                (e.args[1]::VarExpr).name in members
            q = findfirst(==((e.args[1]::VarExpr).name), members)
            return OpExpr(
                "index",
                ASTExpr[VarExpr(stacked), (stack_reads(a) for a in e.args[2:end])..., IntExpr(q)]
            )
        end
        return map_children(stack_reads, e)
    end

    # `ifelse(m == 1, body_1, ifelse(m == 2, body_2, … body_M))`: a scalar-
    # conditioned `ifelse`, so only the selected member's body is evaluated.
    body::ASTExpr = stack_reads(frames[M][3])
    for p in (M - 1):-1:1
        body = OpExpr(
            "ifelse",
            ASTExpr[
                OpExpr("==", ASTExpr[VarExpr(RECURRENCE_MEMBER_SYM), IntExpr(p)]),
                stack_reads(frames[p][3]), body,
            ]
        )
    end
    frame_ranges = Dict{String, Any}(s => ranges[s] for s in idx_names if haskey(ranges, s))
    stacked_ranges = Dict{String, Any}(frame_ranges)
    stacked_ranges[RECURRENCE_MEMBER_SYM] = Any[1, M]
    stacked_rhs = OpExpr(
        "faq", ASTExpr[];
        output_idx = Any[idx_names..., RECURRENCE_MEMBER_SYM],
        ranges = stacked_ranges, expr_body = body
    )
    # The members nothing outside the group reads (see GROUP TEMPORARIES above):
    # every equation but the members' own is walked for their names.
    istemp = fill(false, M)
    if temps !== nothing
        own = Set{Int}(eq_idx)
        mset = Set{String}(members)
        read_outside = Set{String}()
        note(e) = foreach_subexpr_once(e) do x
            x isa VarExpr && x.name in mset && push!(read_outside, x.name)
            nothing
        end
        for (i, eq) in enumerate(equations)
            i in own && continue
            note(eq.lhs)
            note(eq.rhs)
        end
        for (q, m) in enumerate(members)
            istemp[q] = !(m in read_outside)
        end
    end
    dropped = IdDict{Any, Nothing}()
    for (p, (m, i)) in enumerate(zip(members, eq_idx))
        slice = OpExpr(
            "faq", ASTExpr[];
            output_idx = Any[idx_names...],
            ranges = Dict{String, Any}(frame_ranges),
            expr_body = OpExpr(
                "index",
                ASTExpr[VarExpr(stacked), (VarExpr(n) for n in idx_names)..., IntExpr(p)]
            )
        )
        eqn = Equation(VarExpr(m), slice)
        equations[i] = eqn
        istemp[p] && (dropped[eqn] = nothing)
    end
    isets[member_set] = IndexSet("interval"; size = M)
    variables[stacked] = ModelVariable(
        UnknownVariable;
        shape = String[something(decl.shape, String[])..., member_set],
        element_type = decl.element_type,
        description = "the stacked recurrence group $(members) (esm-spec §4.3.1.2), " *
            "introduced by the build"
    )
    insert!(equations, first_eq, Equation(VarExpr(stacked), stacked_rhs))
    if !isempty(dropped)
        filter!(e -> !haskey(dropped, e), equations)
        for (p, m) in enumerate(members)
            istemp[p] && delete!(variables, m)
        end
    end
    temps === nothing || (temps[stacked] = istemp)
    return nothing
end

# The `faq` `rhs` restricted to one cell of its frame `idx` (esm-spec §4.3.1.1
# point 2): its body, or — when ranges other than the frame's are left to
# contract, or a filter or join gates the terms — a scalar `faq` over those, with
# its reduction, filter and join intact.
function _cell_restricted_body(rhs::OpExpr, idx::Vector{String})
    ranges = rhs.ranges === nothing ? Dict{String, Any}() : rhs.ranges
    remaining = Dict{String, Any}(k => v for (k, v) in ranges if !(String(k) in idx))
    gated = rhs.filter !== nothing || rhs.join !== nothing || rhs.key !== nothing ||
        rhs.distinct === true
    (isempty(remaining) && !gated) && return rhs.expr_body::ASTExpr
    return reconstruct(rhs; output_idx = Any[], ranges = remaining)
end

# One frame axis's range for the group frame comparison: its bounds when an
# interval or a dense index set proves them, the authored spec otherwise.
function _group_frame_range(spec, isets::AbstractDict)
    spec === nothing && return nothing
    b = _recurrence_symbol_bounds(spec, isets)
    return b === nothing ? repr(spec) : b
end

# Does `e` read member `peer` at the cell being written — `index(peer, k…)` with
# every index the bare frame symbol of its axis?
function _reads_same_cell(e::ASTExpr, peer::String, idx_names::Vector{String})::Bool
    found = Ref(false)
    foreach_subexpr_once(e) do x
        found[] && return nothing
        if x isa OpExpr && x.op == "index" && length(x.args) == length(idx_names) + 1 &&
                x.args[1] isa VarExpr && (x.args[1]::VarExpr).name == peer &&
                all(
                d -> x.args[d + 1] isa VarExpr && (x.args[d + 1]::VarExpr).name == idx_names[d],
                1:length(idx_names)
            )
            found[] = true
        end
        return nothing
    end
    return found[]
end
