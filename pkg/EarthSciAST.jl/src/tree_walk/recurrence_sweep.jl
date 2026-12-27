# ============================================================
# Causal self-reference (recurrence) — the ordered sweep
# ============================================================
#
# esm-spec §4.3.1.1, CONFORMANCE_SPEC §5.19. An array observed `V` whose defining
# `faq` reads `index(V, …)` at a strictly earlier position along one output axis
# is not a set of independent cells: it is materialized by ONE ordered sweep, the
# recurrence axis outermost and ascending, the other output axes inside it in
# `output_idx` order (the last fastest), each cell PUBLISHED into the observed's
# buffer before the next is evaluated. Nothing here reorders, merges, fuses or
# threads cells (§5.19.2): the sweep is a loop over the cells in that order and
# nothing else.
#
# WHERE IT RUNS. A recurrence observed is always a materialized observed — a
# buffer block above the state in the extended value vector (build.jl,
# "FACTORED array observeds") — under every compiler, and its fill is a sweep
# instead of the fill equation the other materialized observeds compile. Every
# route that fills an observed buffer builds its sweep through
# `_compile_recurrence_sweep` and runs it through `_run_recurrence_sweeps!`: the
# per-call fill levels of the right-hand side (`_fill_obs_levels!`) and the
# observed program behind `observed_field`, the inline-test runner and the output
# sinks, with or without a state (observed_program.jl). That is the one
# implementation §5.19.3b asks for.
#
# THE BODY. The cell's value is the `faq` restricted to that cell (§4.3.1.1 point
# 2): its term resolved and compiled ONCE with every index symbolic — the output
# indices and the contracted ones as loop counters, exactly the term the
# whole-array contraction tier builds (`_resolve_array_contraction_term`) — and
# its reduction the same `_ACFold` that tier folds with: one accumulator seeded
# from the Float64 0̄, the contracted tuples in `Iterators.product` order (the
# first contracted index fastest), a filter as the term's `ifelse(filter, term,
# 0̄)` guard. A self-read in the term is a `_NK_RECUR_GATHER` (compile.jl): it
# reads the observed's own buffer, and only a cell the sweep has already
# published — any other position is `E_TREEWALK_RECUR_UNAVAILABLE`, never the
# zero ghost a state gather reads out of range (§5.19.4).
#
# TWO FORMS OF ONE PROGRAM. `interpreter` walks that body per cell with
# `_eval_node` (`_walk_recurrence!`). `native` emits the sweep as one generated
# function (`_try_codegen_recurrence`): the same loop, the body through the
# scalar-spine emitter `_cg_emit` (array_contraction.jl), whose every arm is the
# walker's arm written as an expression. The two therefore agree bit for bit, and
# the emitted build is independent of the number of cells: every extent, base
# and stride is run-time geometry (`_cg_geo!`), so two sizes of one document emit
# one function. A strict `native` whose emitter declines refuses the rule by name.
#
# PRECISION. The carried value is a cell of the variable, so it is stored at the
# variable's `element_type` at every cell (§5.19.3a). This binding evaluates only
# in binary64, so a recurrence whose variable declares another precision is
# refused rather than folded in binary64 (`_check_recurrence_precision`).

# One recurrence of one fill route: the compiled body and fold, the sweep
# geometry, and how it runs — `gen`, the generated function (`native`), or the
# `_PerCellLicense` the walked form needs (`interpreter`; compiler.jl), so a
# strict plan cannot build a sweep that walks. `nothing` marks the draft the
# emitter reads, which has no run method. Concretely parameterized so a level
# holds its sweeps in a tuple and every call is statically dispatched
# (`_fill_obs_levels!` explains why).
struct _RecurrenceSweep{F, TB}
    name::String
    gen::F                              # generated sweep, license (walked), or draft
    tabs::TB                            # its by-type tab containers
    body::_Node                         # the cell's term (no fold)
    fold::Union{Nothing, _ACFold}        # the cell's reduction, if it contracts
    out_refs::Vector{Base.RefValue{Int}}  # output-index counters, `output_idx` order
    cur::Base.RefValue{Int}             # sweep position of the cell being evaluated
    order::Vector{Int}                  # output axes, outermost first
    lo::Vector{Int}                     # the box's first cell (each axis is lo[d]…lo[d]+dims[d]-1)
    dims::Vector{Int}                   # the box's extents
    base::Int                           # slot of cell lo in the extended vector
    strides::Vector{Int}                # column-major strides of the buffer block
    ncells::Int
    tcache::_SecTCache                  # thread verdict over the lanes (`nest` writing); serial otherwise
end

# The sweep order: the recurrence axis, then the others in `output_idx` order.
_recurrence_order(axis::Int, rank::Int) = vcat(axis, [d for d in 1:rank if d != axis])

# Weight of each axis in the sweep position (0-based), the last of `order` fastest.
function _recurrence_sweep_weights(order::Vector{Int}, dims::Vector{Int})
    w = zeros(Int, length(dims))
    acc = 1
    for j in length(order):-1:1
        w[order[j]] = acc
        acc *= dims[order[j]]
    end
    return w
end

# ---- Recognition at build ---------------------------------------------------

# The recurrence CANDIDATES among `defs`: array-shaped names whose own definition
# reads `index(name, …)` (CONFORMANCE_SPEC §5.19.5 — candidacy, not the
# well-foundedness verdict, which `_recurrence_axis` decides).
function _recurrence_names(defs::AbstractDict, array_shaped)
    out = Set{String}()
    for (name, def) in defs
        name in array_shaped || continue
        recurrence_self_reference_kind(name, def) === :indexed && push!(out, String(name))
    end
    return out
end

# Every self-read `index(name, …)` in `e` (its subscripts), in any
# expression-bearing field.
function _collect_self_read_args!(out::Vector{Vector{ASTExpr}}, e::ASTExpr, name::String)
    foreach_subexpr_once(e) do x
        (
            x isa OpExpr && x.op == "index" && !isempty(x.args) &&
                x.args[1] isa VarExpr && (x.args[1]::VarExpr).name == name
        ) || return nothing
        push!(out, ASTExpr[x.args[2:end]...])
        return nothing
    end
    return out
end

# The recurrence axis of `name`'s definition `def` (a `faq` whose output indices
# are `idx_names`), decided the way the validator decides it (recurrence.jl) but
# against the RESOLVED ranges the build holds, which prove at least as much. A
# document that skipped `validate()` still cannot reach the sweep with a
# self-read that is not well founded: it is refused here with the validator's
# code.
#
# Returns `(axis, max_lag, lag_proven)`: the largest upper bound on the lag along
# the axis over the reads whose lag HAS a static bound (a read with none adds
# nothing, so the value bounds every read only when `lag_proven`), and whether
# every read was proved strictly earlier. Both are reported, never used to
# evaluate: an unproven read is ruled out at run time by the fail-closed
# self-read.
function _recurrence_axis(name::String, def::OpExpr, idx_names::Vector{String})
    env = Dict{String, Tuple{Int, Int}}()
    ranges = _ranges_dict(def)
    for (sym, spec) in ranges
        (spec isa AbstractVector && _is_const_int_range(spec)) || continue
        r = _expand_int_range(spec)
        isempty(r) || (env[String(sym)] = (minimum(r), maximum(r)))
    end
    reads = Vector{ASTExpr}[]
    body = def.expr_body
    body === nothing || _collect_self_read_args!(reads, body, name)
    def.filter === nothing || _collect_self_read_args!(reads, def.filter, name)
    bad(msg) = throw(
        TreeWalkError(
            ERROR_CODES.RECURRENCE_NOT_WELLFOUNDED,
            "'$name': $msg (esm-spec §4.3.1.1)"
        )
    )
    isempty(reads) && throw(
        TreeWalkError(
            ERROR_CODES.RECURRENCE_UNSUPPORTED_FORM,
            "'$name' reads itself outside the body of its defining `faq`; a causal " *
                "self-read must sit in the body a cell evaluates (esm-spec §4.3.1.1)"
        )
    )
    axis = 0
    max_lag = 0
    lag_proven = true
    for args in reads
        length(args) == length(idx_names) ||
            bad(
            "a causal self-read supplies $(length(args)) indices but the frame " *
                "has $(length(idx_names)) axes"
        )
        lagged = 0
        for (d, arg) in enumerate(args)
            # The member axis of a stacked recurrence group (esm-spec §4.3.1.2,
            # recurrence_group.jl): a read SELECTS a member with a constant —
            # the one non-identity index admitted off the recurrence axis.
            if idx_names[d] == RECURRENCE_MEMBER_SYM
                arg isa IntExpr && continue
                bad("a read of the stacked recurrence group does not select a member with a constant")
            end
            aff = _recurrence_affine_in_sym(arg, idx_names[d], env)
            aff === nothing &&
                bad(
                "index $(d - 1) of a causal self-read is not affine in its frame " *
                    "symbol '$(idx_names[d])'"
            )
            coef, konst = aff
            coef == 1 ||
                bad(
                "index $(d - 1) of a causal self-read carries its frame symbol with " *
                    "coefficient $coef, not 1"
            )
            if konst !== nothing
                lag_lo, lag_hi = -konst[2], -konst[1]
                (lag_lo == 0 && lag_hi == 0) && continue
                lag_hi <= 0 &&
                    bad(
                    "a causal self-read names the cell being written, or a later " *
                        "one, on axis '$(idx_names[d])'"
                )
                lag_proven &= lag_lo >= 1
                max_lag = max(max_lag, lag_hi)
            else
                lag_proven = false
            end
            lagged == 0 || bad("a causal self-read is offset on more than one axis")
            lagged = d
        end
        # A stacked group's same-cell read of an EARLIER member (esm-spec
        # §4.3.1.2 rule 1): published in within-cell order, so the fail-closed
        # read admits it exactly when that member precedes this one.
        lagged == 0 && RECURRENCE_MEMBER_SYM in idx_names && continue
        lagged == 0 && bad("a causal self-read is at the same cell on every axis")
        axis == 0 && (axis = lagged)
        axis == lagged ||
            bad(
            "the causal self-reads disagree on the recurrence axis " *
                "('$(idx_names[axis])' and '$(idx_names[lagged])')"
        )
    end
    return axis, max_lag, lag_proven
end

# What `BuildInspection.recurrences` reports for the recurrence `name`, read off
# its compiled sweep `sw` and its definition `def`. Called only once the sweep
# has compiled, so `_recurrence_axis` has already accepted `def` and cannot
# throw here: filling the inspection never decides which error a build raises.
# The extents are the sweep's own box, the cells it publishes.
function _recurrence_info(name::String, def::OpExpr, sw::_RecurrenceSweep)
    axis, max_lag, lag_proven = _recurrence_axis(name, def, _output_idx_strings(def))
    return RecurrenceInfo(
        name, _output_idx_strings(def)[axis], max_lag, lag_proven,
        sw.dims[axis], sw.ncells
    )
end

# §5.19.3a: the carried value is stored at the variable's `element_type` at every
# cell. This binding evaluates in binary64 only (it has no binary32 arithmetic),
# so any other declared precision is refused by name — folding it in binary64
# would return a BETTER answer than the reference, the failure that section pins.
function _check_recurrence_precision(name::String, var)
    et = var === nothing ? nothing : var.element_type
    (et === nothing || et == "Float64") && return nothing
    throw(
        TreeWalkError(
            "E_TREEWALK_UNSUPPORTED_RECURRENCE",
            "'$name' is a recurrence (esm-spec §4.3.1.1) whose variable declares " *
                "element_type $(et). CONFORMANCE_SPEC §5.19.3a requires the carried value " *
                "to be rounded to that precision at every cell, with the body's arithmetic " *
                "in it (esm-spec §11.3.1); this binding evaluates in binary64 only, and " *
                "folding in binary64 would return a more precise answer than the document " *
                "defines. Refusing rather than returning it"
        )
    )
end

# Replace every self-read `index(name, …)` in `e` by the `__recur_read` marker
# that `_compile` lowers to `_NK_RECUR_GATHER`, with the subscripts as its args.
function _mark_self_reads(
        e::ASTExpr, name::String, ref::_RecurGatherRef,
        memo::IdDict{OpExpr, ASTExpr} = IdDict{OpExpr, ASTExpr}()
    )
    e isa OpExpr || return e
    got = get(memo, e, nothing)
    got === nothing || return got
    r = if e.op == "index" && !isempty(e.args) && e.args[1] isa VarExpr &&
            (e.args[1]::VarExpr).name == name
        OpExpr(
            "__recur_read",
            ASTExpr[_mark_self_reads(a, name, ref, memo) for a in e.args[2:end]];
            value = ref
        )
    else
        map_children(c -> _mark_self_reads(c, name, ref, memo), e)
    end
    memo[e] = r
    return r
end

# ---- Build: one recurrence → its sweep ---------------------------------------
#
# `name` is the materialized observed, `def` its definition, `dims` its frame
# (each axis `1…dims[d]`), and the rest the resolve/compile context the fill
# route compiles against, with `var_map`/`array_var_info` the EXTENDED layout
# that carries the buffer block.
#
# The block is the whole frame except in a range-restricted program
# (range_restricted.jl), where it may cover only the cells the program needs.
# The sweep runs over the block: every self-read has lag 0 off the recurrence
# axis, so off that axis a cell of the block reads only cells of the block, and
# a block starting at position 1 of the recurrence axis (the whole axis, or a
# prefix of it) holds every earlier cell a self-read can name. A restriction
# that would drop earlier positions of the recurrence axis is refused by the
# restriction's own analysis, once (`_refuse_cut_recurrences` for a decomposed
# axis; a lane program refuses the self-read that leaves its lane). Should a
# block ever start later anyway, nothing reads a value it does not hold: the
# first position's self-read lands outside the box and faults
# (`E_TREEWALK_RECUR_UNAVAILABLE`, `_eval_recur_gather`).
function _compile_recurrence_sweep(
        name::String, def::ASTExpr, dims::Vector{Int},
        var, resolved_obs::Dict{String, ASTExpr}, array_var_info,
        var_map::AbstractDict{String, Int}, const_registry::AbstractDict,
        pgather::AbstractDict, param_sym_set, reg_funcs
    )
    _check_recurrence_precision(name, var)
    (
        def isa OpExpr && _is_faq_op((def::OpExpr).op) &&
            (def::OpExpr).expr_body !== nothing
    ) ||
        throw(
        TreeWalkError(
            ERROR_CODES.RECURRENCE_UNSUPPORTED_FORM,
            "'$name' reads itself but its definition is not a `faq` over its axes; " *
                "a recurrence is one `faq` with the base case as an `ifelse` guard in " *
                "the body (esm-spec §4.3.1.1)"
        )
    )
    dop = def::OpExpr
    idx_names = _output_idx_strings(dop)
    rank = length(idx_names)
    rank == length(dims) ||
        throw(
        TreeWalkError(
            ERROR_CODES.RECURRENCE_UNSUPPORTED_FORM,
            "'$name': its defining `faq` has $rank output indices but the variable " *
                "has $(length(dims)) axes"
        )
    )
    axis, _, _ = _recurrence_axis(name, dop, idx_names)
    order = _recurrence_order(axis, rank)
    blk = _layout_block(var_map, name)
    blk === nothing && throw(
        TreeWalkError(
            "E_TREEWALK_UNSUPPORTED_RECURRENCE",
            "'$name' has no buffer block in this build's layout"
        )
    )
    lo = copy(blk.lo)
    ext = Int[blk.hi[d] - blk.lo[d] + 1 for d in eachindex(lo)]
    rg = _RecurGather(
        name, lo, ext, _recurrence_sweep_weights(order, ext),
        blk.base, copy(blk.strides), Ref(0)
    )

    # The cell body: the `faq`'s term, its filter as the term's guard, the
    # observeds this build inlines substituted, every self-read marked.
    ranges = _ranges_dict(dop)
    oplus, zerobar = _aggregate_oplus_identity(dop.semiring, dop.reduce)
    contract_names = _contracted_index_names(ranges, idx_names)
    term = dop.expr_body::ASTExpr
    dop.filter === nothing ||
        (term = OpExpr("ifelse", ASTExpr[dop.filter, term, NumExpr(zerobar)]))
    isempty(resolved_obs) || (term = _sub_preserving(term, resolved_obs))
    term = _mark_self_reads(term, name, _RecurGatherRef(rg))
    got = _resolve_array_contraction_term(
        term, idx_names, contract_names,
        array_var_info, var_map, const_registry, pgather
    )
    got === nothing && throw(
        TreeWalkError(
            "E_TREEWALK_UNSUPPORTED_RECURRENCE",
            "the body of recurrence '$name' does not resolve with its indices kept " *
                "symbolic (a read this build can only resolve at a concrete cell, such as a " *
                "live forcing buffer gathered at a loop index), so it has no sweep"
        )
    )
    out_refs, contract_refs, resolved = got
    body = _compile(resolved, var_map, param_sym_set, reg_funcs)
    fold = nothing
    if !isempty(contract_names)
        contract_ranges = Vector{Any}[_as_type(Vector{Any}, collect(ranges[n])) for n in contract_names]
        contract_const = Union{Vector{Int}, Nothing}[
            _is_const_int_range(r) ? collect(_expand_int_range(r)) : nothing
                for r in contract_ranges
        ]
        rev = _reverse_window(dop.filter, contract_names, idx_names)
        fold = if dop.join_gates !== nothing || rev || any(c -> c === nothing, contract_const)
            # Per-cell admitted tuples, indexed by the cell's position in
            # `Iterators.product` order over the block's output ranges —
            # dimension 1 fastest, which for the dense block is the buffer
            # offset.
            _array_contraction_table(
                contract_refs, idx_names,
                [collect(lo[d]:blk.hi[d]) for d in 1:rank], contract_names,
                contract_ranges, contract_const, dop.join_gates, oplus, zerobar,
                const_registry; reverse = rev
            )
        else
            _ACFold(
                contract_refs, Symbol(oplus), zerobar,
                StepRange{Int, Int}[
                    (
                        r = _expand_int_range(c);
                        first(r):step(r):last(r)
                    )
                        for c in contract_ranges
                ]
            )
        end
    end
    ncells = prod(ext)
    draft = _RecurrenceSweep(
        name, nothing, (), body, fold, out_refs, rg.cur,
        order, lo, ext, blk.base, copy(blk.strides), ncells, _SecTCache(0, false)
    )
    if _codegen_disabled()
        return _walked_recurrence(
            draft, _percell_license(
                name,
                "an ordered recurrence sweep (esm-spec §4.3.1.1) under this compiler has " *
                    "only its walked form, which evaluates the body as a tree per cell"
            )
        )
    end
    gen = _try_codegen_recurrence(
        draft; member = something(findfirst(==(RECURRENCE_MEMBER_SYM), idx_names), 0)
    )
    if gen isa Symbol
        return _walked_recurrence(
            draft, _percell_license(
                name,
                "the emitter for its ordered recurrence sweep (esm-spec §4.3.1.1) " *
                    "declined ($(gen)), and the walked form evaluates the body as a tree per " *
                    "cell. Build with compiler=:interpreter to run it"
            )
        )
    end
    _note_recurrence!(:recurrence_sweep)
    return gen
end

# The walked form of a drafted sweep: the interpreter's, so it carries a license.
function _walked_recurrence(d::_RecurrenceSweep{Nothing}, lic::_PerCellLicense)
    _note_recurrence!(:recurrence_walk)
    return _RecurrenceSweep(
        d.name, lic, (), d.body, d.fold, d.out_refs, d.cur,
        d.order, d.lo, d.dims, d.base, d.strides, d.ncells, _SecTCache(0, false)
    )
end

# The cascade tally and the compiler report row for one recurrence: `native`'s
# emitted sweep is its own tier; the walked form is the interpreter's.
function _note_recurrence!(k::Symbol)
    lock(_CASCADE_TALLY_LOCK) do
        _CASCADE_TALLY[k] = get(_CASCADE_TALLY, k, 0) + 1
    end
    rec = _build_record()
    rec === nothing || (rec.tally[k] = get(rec.tally, k, 0) + 1)
    return nothing
end
_recurrence_tier(sw::_RecurrenceSweep) =
    sw.gen isa _PerCellLicense ? :interpreter : :recurrence_sweep

# ---- Run ---------------------------------------------------------------------

@inline _run_recurrence_sweeps!(::Tuple{}, ue, p, t, ::Type{T}) where {T} = nothing
@inline function _run_recurrence_sweeps!(sws::Tuple, ue, p, t, ::Type{T}) where {T}
    _run_recurrence_sweep!(sws[1], ue, p, t, T)
    return _run_recurrence_sweeps!(Base.tail(sws), ue, p, t, T)
end

@inline function _run_recurrence_sweep!(
        sw::_RecurrenceSweep{_PerCellLicense}, ue, p, t,
        ::Type{T}
    ) where {T}
    _walk_recurrence!(sw, ue, p, t, T)
    return nothing
end
# The emitted sweep takes a chunk number and a chunk count: the `nest` writing
# runs the lanes `_chunk_ordinals` gives that chunk, the `cell` writing ignores
# them (it is always called as chunk 1 of 1). A lane writes only its own cells
# and reads, of the sweep's block, only its own, so chunks of lanes commute and
# the values are those of the serial sweep whichever thread runs which lane.
struct _RecurChunk{F, TB}
    f::F
    tabs::TB
end
@inline (b::_RecurChunk)(args, c::Int, nchunks::Int) =
    b.f(args[1], args[2], args[3], b.tabs, c, nchunks)

@inline function _run_recurrence_sweep!(
        sw::_RecurrenceSweep, ue, p, t,
        ::Type{T}
    ) where {T}
    tc = sw.tcache
    if _threads_available() && _sec_prep_threads!(tc).state == 1
        _run_chunked!(tc, _RecurChunk(sw.gen, sw.tabs), (ue, p, t))
    else
        sw.gen(ue, p, t, sw.tabs, 1, 1)
    end
    return nothing
end

# The walked form: the cells in sweep order, each evaluated and published before
# the next. Position `c` decodes into the output indices with the last axis of
# `order` fastest.
function _walk_recurrence!(
        sw::_RecurrenceSweep{_PerCellLicense}, ue, p, t,
        ::Type{T}
    ) where {T}
    refs = sw.out_refs
    order = sw.order
    lo = sw.lo
    dims = sw.dims
    strides = sw.strides
    @inbounds for c in 0:(sw.ncells - 1)
        r = c
        for j in length(order):-1:1
            ax = order[j]
            refs[ax][] = lo[ax] + r % dims[ax]
            r = div(r, dims[ax])
        end
        sw.cur[] = c
        off = 0
        for d in eachindex(refs)
            off += (refs[d][] - lo[d]) * strides[d]
        end
        fold = sw.fold
        v = fold === nothing ? _eval_node(sw.body, ue, p, t, T) :
            _recur_fold(fold, off + 1, sw.body, ue, p, t, T)
        ue[sw.base + off] = v
    end
    return nothing
end

@inline _recur_oplus(op::Symbol, a, b) =
    op === :+ ? a + b : op === :* ? a * b : op === :max ? max(a, b) :
    op === :min ? min(a, b) : op === :or ? _or_combine(a, b) :
    throw(
        TreeWalkError(
            "E_TREEWALK_ARRAYOP_UNKNOWN_REDUCE",
            "no fold for the reduction '$op' in a recurrence body"
        )
    )

# The cell's reduction, as `_cg_fold` (array_contraction.jl) emits it: one
# accumulator seeded from the Float64 0̄, the TABLE form's entries for the cell at
# product position `pc`, or the STATIC form's nested loops with the first
# contracted index innermost.
function _recur_fold(fold::_ACFold, pc::Int, body::_Node, ue, p, t, ::Type{T}) where {T}
    acc = fold.zerobar
    op = fold.op
    if _acfold_is_table(fold)
        @inbounds for e in fold.seg[pc]:(fold.seg[pc + 1] - 1)
            for r in eachindex(fold.refs)
                fold.refs[r][] = fold.cols[r][e]
            end
            acc = _recur_oplus(op, acc, _eval_node(body, ue, p, t, T))
        end
        return acc
    end
    return _recur_fold_static(fold, length(fold.refs), acc, body, ue, p, t, T)
end

function _recur_fold_static(
        fold::_ACFold, d::Int, acc, body::_Node, ue, p, t,
        ::Type{T}
    ) where {T}
    ref = fold.refs[d]
    @inbounds for k in fold.ranges[d]
        ref[] = k
        acc = d == 1 ? _recur_oplus(fold.op, acc, _eval_node(body, ue, p, t, T)) :
            _recur_fold_static(fold, d - 1, acc, body, ue, p, t, T)
    end
    return acc
end

# ---- native: the sweep as one generated function -----------------------------
#
# TWO WRITINGS OF THE SAME CELLS. Every cell's value is the same expression in
# both, evaluated in binary64 from the same inputs, so they agree bit for bit;
# what differs is the loop around the cells.
#
# `cell` (the first writing, `_try_codegen_recurrence_cell`): one loop over the
# sweep position `c`, the output indices decoded from it by a remainder and a
# division per axis, exactly as `_walk_recurrence!` decodes them. For a stacked
# recurrence group (recurrence_group.jl) the cell body is the chain
# `ifelse(member == 1, body_1, ifelse(member == 2, body_2, …))`, so member `p` of
# `M` pays `p` comparisons before its own arithmetic: on a 72-member group (the
# 4 x 4 block elimination of a radiative-transfer column) that is 2,628
# comparisons and 360 integer divisions per frame cell around the arithmetic.
#
# `nest` (the default, below): plain nested loops over the output indices, no
# decoding. A self-read has lag 0 off the recurrence axis (`_recurrence_axis`),
# so the cells of one LANE (one position of every other frame axis) depend on
# no other lane: the lanes are the outer loops and each lane runs its whole
# recurrence, with the same values as the ordered sweep. On a stacked group
# whose member axis is the trailing one, the member loop is written out: `M`
# cell bodies in member order, each the chain resolved for its member at build
# (`_recur_member_body`), so no comparison is left in the loop.
#
# A self-read still compares its own sweep position against the cell's
# (`_cg_recur_gather`): `c` is computed from the indices, not counted, and is
# the position the ordered sweep gives the cell.
#
# ESS_RECURRENCE_SWEEP=cell (read at build) selects the first writing.
_recurrence_sweep_form() = get(ENV, "ESS_RECURRENCE_SWEEP", "nest") == "cell" ? :cell : :nest

# The members of a stacked group this emitter writes out. A group larger than
# this keeps the member loop (and its chain): the emitted function grows with
# the sum of the member bodies either way, but a written-out member loop also
# gives up the one-function-for-every-size property along that axis, which is
# only harmless because the member count is a property of the document.
const _RECUR_MEMBER_UNROLL_MAX = 1024

# `member == q` as the stacking writes it (`==` of the member axis's counter and
# an integer literal, either way round): `q`. Anything else: `nothing`.
function _recur_member_test(c::_Node, mref)
    (c.kind === _NK_OP && c.op === :(==) && length(c.children) == 2) || return nothing
    a, b = c.children
    v = if a.kind === _NK_LOOPVAR && a.payload === mref && b.kind === _NK_LITERAL
        b.literal
    elseif b.kind === _NK_LOOPVAR && b.payload === mref && a.kind === _NK_LITERAL
        a.literal
    else
        return nothing
    end
    return isinteger(v) ? Int(v) : nothing
end

# The stacked cell body with the member axis fixed at `p`: every
# `ifelse(member == q, a, b)` replaced by `a` (q == p) or `b` (q != p), which is
# what evaluating it at that member returns. A node the walk does not change is
# returned as it is, so shared sub-trees stay shared.
function _recur_member_body(nd::_Node, mref, p::Int, memo::_NodeMap{_Node}, nres::Base.RefValue{Int})
    got = get(memo, nd, nothing)
    got === nothing || return got
    r = nd
    q = (nd.kind === _NK_OP && nd.op === :ifelse && length(nd.children) == 3) ?
        _recur_member_test(nd.children[1], mref) : nothing
    if q !== nothing
        nres[] += 1
        r = _recur_member_body(nd.children[q == p ? 2 : 3], mref, p, memo, nres)
    elseif !isempty(nd.children)
        ch = _Node[_recur_member_body(c, mref, p, memo, nres) for c in nd.children]
        any(i -> ch[i] !== nd.children[i], eachindex(ch)) &&
            (r = _Node(nd.kind, nd.op, nd.literal, nd.idx, nd.sym, nd.payload, ch))
    end
    memo[nd] = r
    return r
end

# What a self-read needs to know of the `nest` writing's cell while that cell's
# body is emitted (`_cg_recur_gather_nest`). Held in the emitting task's local
# storage for the duration of the emission.
struct _RecurNest
    cur::Base.RefValue{Int}               # the sweep's cursor: identifies its own self-reads
    out_refs::Vector{Base.RefValue{Int}}
    isyms::Vector{Symbol}                 # the output-index locals
    lo::Vector{Any}
    st::Vector{Any}
    axis::Int
    member::Int                           # the written-out member axis, or 0
    p::Base.RefValue{Int}                 # the member whose body is being emitted
    offv::Symbol                          # buffer offset of the cell being written
    nfast::Base.RefValue{Int}
    nslow::Base.RefValue{Int}
    mv::Vector{Symbol}                    # written-out member axis: the local that holds each member's value of the cell being written
    nlocal::Base.RefValue{Int}
    lagged::Vector{Bool}                  # written-out member axis: members the group reads at an earlier position
    previous::Vector{Symbol}              # optional per-lane locals from the immediately preceding position
    carried::Vector{Bool}                 # members actually read at lag one
end

# A subscript that is the axis's own counter minus an integer constant: that
# constant (the lag; 0 for the counter itself). Anything else: `nothing`.
function _recur_sub_lag(c::_Node, ref)
    c.kind === _NK_LOOPVAR && return c.payload === ref ? 0 : nothing
    (c.kind === _NK_OP && length(c.children) == 2) || return nothing
    a, b = c.children
    isctr(x) = x.kind === _NK_LOOPVAR && x.payload === ref
    isint(x) = x.kind === _NK_LITERAL && isinteger(x.literal) && abs(x.literal) < 1.0e9
    c.op === :- && isctr(a) && isint(b) && return Int(b.literal)
    c.op === :+ && isctr(a) && isint(b) && return -Int(b.literal)
    c.op === :+ && isctr(b) && isint(a) && return -Int(a.literal)
    return nothing
end

# A self-read in the `nest` writing whose every subscript is the cell's own
# index (off the recurrence axis), the recurrence counter minus a constant lag,
# and — on a written-out member axis — a member constant. Its slot is then the
# cell's own buffer offset shifted by the lag and the member distance, in
# integer arithmetic, and what `_cg_recur_gather` checks per read is known when
# the code is written: the off-axis subscripts are the cell's (inside the block
# because the cell is), the member is inside the frame, and the cell read is
# published before this one (an earlier position of the lane, or an earlier
# member of the same frame cell). One check is left for a lagged read: that the
# earlier position is inside the block, which is where the general read faults
# too. `nothing` for any other read: the general emission then writes it.
function _cg_recur_gather_nest(ctx::_CGCtx, ni::_RecurNest, nd::_Node, rg::_RecurGather, cv::Symbol)
    ch = nd.children
    rank = length(ni.isyms)
    length(ch) == rank || return nothing
    lag = 0
    dm = 0
    q = 0
    for d in 1:rank
        c = ch[d]
        if d == ni.member
            (c.kind === _NK_LITERAL && isinteger(c.literal)) || return nothing
            q = Int(c.literal)
            (1 <= q <= rg.dims[d] && rg.lo[d] == 1) || return nothing
            dm = q - ni.p[]
        else
            k = _recur_sub_lag(c, ni.out_refs[d])
            k === nothing && return nothing
            if d == ni.axis
                lag = k
            elseif k != 0
                return nothing
            end
        end
    end
    (lag >= 1 || (lag == 0 && ni.member != 0 && dm < 0)) || return nothing
    (lag >= 1 && ni.member != 0) && (ni.lagged[q] = true)
    base = _cg_geo!(ctx, rg.base, (rg, :base))
    slot = Any[base, ni.offv]
    lag == 0 || push!(slot, :($(-lag) * $(ni.st[ni.axis])))
    dm == 0 || push!(slot, :($dm * $(ni.st[ni.member])))
    # A member of the cell being written (lag 0, an earlier member): its value
    # is still in the local it was assigned to before it was stored — the same
    # value the store put in the buffer (`_try_codegen_recurrence`).
    if lag == 0
        ni.nlocal[] += 1
        return ni.mv[q]
    end
    # Only direct one-step reads within a written-out group are eligible.
    # The original availability test below still rejects a first-position
    # read. Keep the buffer stores for longer lags and external consumers.
    rd = if lag == 1 && ni.member != 0 && !isempty(ni.previous)
        ni.carried[q] = true
        ni.previous[q]
    else
        :(u[$(_cg_foldl(:+, slot))])
    end
    a = ni.isyms[ni.axis]
    subs = Any[d == ni.axis ? :($a - $lag) : d == ni.member ? q : ni.isyms[d] for d in 1:rank]
    return :(
        ($a - $lag >= $(ni.lo[ni.axis])) ? $rd :
            _recur_unavailable_at($(_cg_tab!(ctx, rg)), $cv, Int[$(subs...)])
    )
end

# Are two nodes the same expression? The same object, or the same kind, operator,
# literal and children, with a gather's array compared by its buffer.
function _recur_same_node(a::_Node, b::_Node)
    a === b && return true
    (
        a.kind === b.kind && a.op === b.op && a.idx == b.idx && a.sym === b.sym &&
            reinterpret(UInt64, a.literal) == reinterpret(UInt64, b.literal) &&
            length(a.children) == length(b.children)
    ) || return false
    pa, pb = a.payload, b.payload
    (
        pa === pb || (
            pa isa _ConstGatherArray && pb isa _ConstGatherArray && pa.flat === pb.flat &&
                pa.strides == pb.strides && pa.dims == pb.dims && pa.boundary == pb.boundary
        )
    ) || return false
    return all(i -> _recur_same_node(a.children[i], b.children[i]), eachindex(a.children))
end

# Does `n` have the same value at every cell of a lane? Literals, operators over
# such, gathers of other arrays whose subscripts are such, and the counters of
# the lane axes (not the recurrence axis, not the member axis, not the sweep
# position, and no read of the recurrence itself or of a state).
function _recur_lane_invariant(n::_Node, lane_refs)
    k = n.kind
    k === _NK_LITERAL && return true
    k === _NK_LOOPVAR && return any(r -> n.payload === r, lane_refs)
    (k === _NK_OP || k === _NK_CONST_GATHER || k === _NK_LIVE_GATHER) ||
        return k === _NK_PARAM_GATHER && isempty(n.children)
    return all(c -> _recur_lane_invariant(c, lane_refs), n.children)
end

# LANE GUARD. When every member's cell body is `ifelse(g, k_p, body_p)` with one
# and the same condition `g` that does not vary along the lane and literal
# `k_p`, the condition is tested once per lane: a lane where it holds is filled
# with the literals, the others run the bodies. Each cell gets the value the
# `ifelse` gives it. (A column of a radiative-transfer solve that lies in the
# dark is such a lane.) Returns `(g, [k_1 … k_M])`, or `nothing`.
function _recur_common_guard(bps::Vector{_Node}, lane_refs)
    isempty(bps) && return nothing
    g = nothing
    lits = Float64[]
    for b in bps
        (b.kind === _NK_OP && b.op === :ifelse && length(b.children) == 3) || return nothing
        c, k = b.children[1], b.children[2]
        k.kind === _NK_LITERAL || return nothing
        if g === nothing
            _recur_lane_invariant(c, lane_refs) || return nothing
            g = c
        else
            _recur_same_node(g, c) || return nothing
        end
        push!(lits, k.literal)
    end
    return (g, lits)
end

function _try_codegen_recurrence(sw::_RecurrenceSweep; member::Int = 0)
    _recurrence_sweep_form() === :cell && return _try_codegen_recurrence_cell(sw)
    ctx = _CGCtx(_codegen_node_budget())
    kc = _CGScalarCtx()
    cv = _cg_name(ctx, "c")
    kc.loops[sw.cur] = cv
    rank = length(sw.dims)
    isyms = Symbol[_cg_name(ctx, "oi") for _ in 1:rank]
    for d in 1:rank
        kc.loops[sw.out_refs[d]] = isyms[d]
        # The frame counters' ranges, as every other loop of the scalar tier
        # declares its own (`kc.spans`): a read of another array whose subscript
        # is then known to stay on its axis is emitted without the per-read
        # boundary test (`_cg_const_gather`).
        kc.spans[sw.out_refs[d]] = (sw.lo[d], sw.lo[d] + sw.dims[d] - 1)
    end
    axis = sw.order[1]
    w = _recurrence_sweep_weights(sw.order, sw.dims)
    # The member axis of a stacked group is written out when it is laid out as
    # the stacking lays it out: the trailing axis (so the innermost of the
    # sweep), members 1…M from the block's first cell, and no fold of its own.
    M = (
        member != 0 && member != axis && sw.order[end] == member &&
            sw.fold === nothing && sw.lo[member] == 1 &&
            sw.dims[member] <= _RECUR_MEMBER_UNROLL_MAX
    ) ? sw.dims[member] : 0
    # The lanes, outermost first: the frame axes other than the recurrence axis
    # (and the written-out member axis), the last one outermost, so that a
    # column-major block is walked with its largest stride outermost.
    lanes = Int[d for d in rank:-1:1 if d != axis && !(M > 0 && d == member)]
    lo = Any[_cg_geo!(ctx, sw.lo[d], (sw.lo, d)) for d in 1:rank]
    len = Any[_cg_geo!(ctx, sw.dims[d], (sw.dims, d)) for d in 1:rank]
    st = Any[_cg_geo!(ctx, sw.strides[d], (sw.strides, d), true) for d in 1:rank]
    wt = Any[_cg_geo!(ctx, w[d], (w, d), true) for d in 1:rank]
    kvs = Symbol[]
    if sw.fold !== nothing
        for r in sw.fold.refs
            kv = _cg_name(ctx, "kk")
            kc.loops[r] = kv
            push!(kvs, kv)
        end
    end
    pcv = _cg_name(ctx, "pc")
    offv = _cg_name(ctx, "off")
    cells = Any[]
    nres = Ref(0)
    gcond = Ref{Any}(nothing)             # the lane guard's condition as emitted, and each member's literal under it
    glits = Float64[]
    mv = Symbol[_cg_name(ctx, "mv") for _ in 1:M]
    carry = M > 0 && get(ENV, "ESS_RECURRENCE_GROUP_CARRY", "") == "1"
    previous = carry ? Symbol[_cg_name(ctx, "prev") for _ in 1:M] : Symbol[]
    ni = _RecurNest(
        sw.cur, sw.out_refs, isyms, lo, st, axis, M > 0 ? member : 0, Ref(0), offv,
        Ref(0), Ref(0), mv, Ref(0), fill(false, M), previous, fill(false, M)
    )
    try
        task_local_storage(:ess_recur_nest, ni) do
            if M > 0
                mref = sw.out_refs[member]
                bps = _Node[_recur_member_body(sw.body, mref, p, _NodeMap{_Node}(), nres) for p in 1:M]
                guard = _recur_common_guard(bps, Any[sw.out_refs[d] for d in lanes])
                if guard !== nothing
                    gcond[] = _cg_emit(ctx, kc, guard[1])
                    append!(glits, guard[2])
                    bps = _Node[b.children[3] for b in bps]
                end
                for p in 1:M
                    ni.p[] = p
                    push!(cells, _cg_emit(ctx, kc, bps[p]))
                end
            else
                term = _cg_emit(ctx, kc, sw.body)
                push!(cells, sw.fold === nothing ? term : _cg_fold(ctx, sw.fold, pcv, kvs, term))
            end
        end
    catch err
        err isa _CodegenDecline || rethrow()
        return err.reason
    end
    base = _cg_geo!(ctx, sw.base, (sw, :base))
    cl = _cg_name(ctx, "cl")      # sweep position and buffer offset of the lane …
    ol = _cg_name(ctx, "ol")
    ca = _cg_name(ctx, "ca")      # … and of the lane's cell at this position of the recurrence axis
    oa = _cg_name(ctx, "oa")
    # Each member's value is held in a local of the lane's loop body as well as
    # stored: a later member of the same cell reads the local
    # (`_cg_recur_gather_nest`), not the buffer. The local is the value
    # converted to the buffer's element type, i.e. what the store writes and a
    # load would read back.
    # A group TEMPORARY (recurrence_group.jl: no equation outside the group reads
    # it, and the stacked model holds no array for it) is not stored when the
    # group reads it only at the cell being written, where the local serves.
    # Any read this emitter did not write as a direct one keeps every store.
    gt = get(task_local_storage(), :ess_group_temporaries, nothing)
    tq = (M > 0 && gt isa AbstractDict) ? get(gt, sw.name, nothing) : nothing
    nostore = Bool[
        tq !== nothing && length(tq) == M && tq[p] && !ni.lagged[p] && ni.nslow[] == 0
            for p in 1:M
    ]
    inner = if M > 0
        Expr(
            :block, (
                :(
                        local $(mv[p]) = $(
                            Expr(
                                :let, Expr(:block), Expr(
                                    :block,
                                    :(local $(isyms[member]) = $p),
                                    :(local $cv = $ca + $(p - 1) * $(wt[member])),
                                    :(local $offv = $oa + $(p - 1) * $(st[member])),
                                    :(local $pcv = $offv + 1),
                                    :(local _cgmvv = convert(eltype(u), $(cells[p]))),
                                    (nostore[p] ? () : (:(u[$base + $offv] = _cgmvv),))...,
                                    :_cgmvv
                                )
                            )
                        )
                    ) for p in 1:M
            )...
        )
    else
        Expr(
            :block,
            :(local $cv = $ca),
            :(local $offv = $oa),
            :(local $pcv = $offv + 1),
            :(u[$base + $offv] = $(cells[1]))
        )
    end
    # Update only after the whole frame. A later member may still need
    # another member's old value even after that member has been rewritten.
    # mv holds exactly the converted value used for the buffer store.
    carried = findall(ni.carried)
    for p in carried
        push!(inner.args, :($(previous[p]) = $(mv[p])))
    end
    along(body) = quote
        for $(isyms[axis]) in $(lo[axis]):($(lo[axis]) + $(len[axis]) - 1)
            local $ca = $cl + ($(isyms[axis]) - $(lo[axis])) * $(wt[axis])
            local $oa = $ol + ($(isyms[axis]) - $(lo[axis])) * $(st[axis])
            $body
        end
    end
    walk = if gcond[] === nothing
        along(inner)
    else
        # the lane guard (`_recur_common_guard`): the members' literals where it holds
        fillk = Expr(
            :block, (
                :(u[$base + $oa + $(p - 1) * $(st[member])] = convert(eltype(u), $(glits[p])))
                    for p in 1:M if !nostore[p]
            )...
        )
        :(
            if $(gcond[]) != 0
                $(along(fillk))
            else
                $(along(inner))
            end
        )
    end
    nest = quote
        $((:(local $(previous[p])) for p in carried)...)
        local $cl = $(_cg_foldl(:+, Any[0, (:(($(isyms[d]) - $(lo[d])) * $(wt[d])) for d in lanes)...]))
        local $ol = $(_cg_foldl(:+, Any[0, (:(($(isyms[d]) - $(lo[d])) * $(st[d])) for d in lanes)...]))
        $walk
    end
    # The lanes as ONE loop over their ordinal (the lowest lane axis fastest),
    # so that a chunk is a run of ordinals: `_chunk_ordinals` of the lane count.
    lv = _cg_name(ctx, "ln")
    rv = _cg_name(ctx, "r")
    seek = Any[:(local $rv = $lv)]
    for d in reverse(lanes)
        push!(seek, :(local $(isyms[d]) = $(lo[d]) + $rv % $(len[d])))
        push!(seek, :($rv = div($rv, $(len[d]))))
    end
    nlv = _cg_name(ctx, "nl")
    la = _cg_name(ctx, "la")
    lz = _cg_name(ctx, "lz")
    ln = LineNumberNode(0, Symbol("ess-recurrence-sweep"))
    loop = quote
        $(ctx.geosink...)
        local $nlv = $(_cg_foldl(:*, Any[1, (len[d] for d in lanes)...]))
        local ($la, $lz) = _chunk_ordinals($nlv, _cgc, _cgn)
        for $lv in $la:($lz - 1)
            $(seek...)
            $nest
        end
    end
    ngrp = length(ctx.tab_types)
    grpstmts = Any[:(local $(_cg_grp_sym(g)) = tabs[$g]) for g in 1:ngrp]
    ex = Expr(
        :function, Expr(:tuple, :u, :p, :t, :tabs, :_cgc, :_cgn),
        Expr(
            :block, grpstmts...,
            :(local _cgT = _rhs_value_type(u, p, t)),
            ctx.helpers...,
            Expr(:macrocall, Symbol("@inbounds"), ln, loop),
            :(return nothing)
        )
    )
    f = RuntimeGeneratedFunctions.RuntimeGeneratedFunction(
        @__MODULE__, @__MODULE__, ex
    )
    tabpack = ntuple(g -> Vector{ctx.tab_types[g]}(ctx.tab_objs[g]), ngrp)
    nlanes = prod(Int[sw.dims[d] for d in lanes]; init = 1)
    get(ENV, "ESS_RECURRENCE_SWEEP_REPORT", "") == "1" && println(
        "ess recurrence sweep '", first(sw.name, 60), "': nest form, ", sw.ncells, " cells, ",
        nlanes, " lanes (", length(lanes), " axes), ", M, " members written out, ", nres[],
        " member tests resolved, self-reads ", ni.nfast[], " direct (", ni.nlocal[], " of them from the cell's locals) + ", ni.nslow[], " general; ",
        count(nostore), " members not stored (temporaries)", gcond[] === nothing ? "" : "; lane guard tested once per lane",
        isempty(carried) ? "" : "; carry from previous position: $(length(carried)) members"
    )
    return _RecurrenceSweep(
        sw.name, f, tabpack, sw.body, sw.fold, sw.out_refs, sw.cur,
        sw.order, sw.lo, sw.dims, sw.base, sw.strides, sw.ncells,
        _SecTCache(nlanes, true, _ac_work(sw.ncells, sw.fold, sw.body))
    )
end

# The first writing (see above): one loop over the sweep position.
function _try_codegen_recurrence_cell(sw::_RecurrenceSweep)
    ctx = _CGCtx(_codegen_node_budget())
    kc = _CGScalarCtx()
    cv = _cg_name(ctx, "c")
    kc.loops[sw.cur] = cv
    rank = length(sw.dims)
    isyms = Symbol[_cg_name(ctx, "oi") for _ in 1:rank]
    for d in 1:rank
        kc.loops[sw.out_refs[d]] = isyms[d]
    end
    rv = _cg_name(ctx, "r")
    seek = Any[:(local $rv = $cv)]
    for j in rank:-1:1
        ax = sw.order[j]
        len = _cg_geo!(ctx, sw.dims[ax], (sw.dims, ax))
        lo = _cg_geo!(ctx, sw.lo[ax], (sw.lo, ax))
        push!(seek, :(local $(isyms[ax]) = $lo + $rv % $len))
        push!(seek, :($rv = div($rv, $len)))
    end
    offv = _cg_name(ctx, "off")
    off = Any[0]
    for d in 1:rank
        st = _cg_geo!(ctx, sw.strides[d], (sw.strides, d), true)
        lo = _cg_geo!(ctx, sw.lo[d], (sw.lo, d))
        push!(off, :(($(isyms[d]) - $lo) * $st))
    end
    push!(seek, :(local $offv = $(_cg_foldl(:+, off))))
    kvs = Symbol[]
    if sw.fold !== nothing
        for r in sw.fold.refs
            kv = _cg_name(ctx, "kk")
            kc.loops[r] = kv
            push!(kvs, kv)
        end
    end
    pcv = _cg_name(ctx, "pc")
    cell = try
        term = _cg_emit(ctx, kc, sw.body)
        sw.fold === nothing ? term : _cg_fold(ctx, sw.fold, pcv, kvs, term)
    catch err
        err isa _CodegenDecline || rethrow()
        return err.reason
    end
    base = _cg_geo!(ctx, sw.base, (sw, :base))
    ncells = _cg_geo!(ctx, sw.ncells, (sw, :ncells))
    ln = LineNumberNode(0, Symbol("ess-recurrence-sweep"))
    loop = quote
        $(ctx.geosink...)
        for $cv in 0:($ncells - 1)
            $(seek...)
            local $pcv = $offv + 1
            u[$base + $offv] = $cell
        end
    end
    ngrp = length(ctx.tab_types)
    grpstmts = Any[:(local $(_cg_grp_sym(g)) = tabs[$g]) for g in 1:ngrp]
    ex = Expr(
        :function, Expr(:tuple, :u, :p, :t, :tabs, :_cgc, :_cgn),
        Expr(
            :block, grpstmts...,
            :(local _cgT = _rhs_value_type(u, p, t)),
            ctx.helpers...,
            Expr(:macrocall, Symbol("@inbounds"), ln, loop),
            :(return nothing)
        )
    )
    f = RuntimeGeneratedFunctions.RuntimeGeneratedFunction(
        @__MODULE__, @__MODULE__, ex
    )
    tabpack = ntuple(g -> Vector{ctx.tab_types[g]}(ctx.tab_objs[g]), ngrp)
    return _RecurrenceSweep(
        sw.name, f, tabpack, sw.body, sw.fold, sw.out_refs, sw.cur,
        sw.order, sw.lo, sw.dims, sw.base, sw.strides, sw.ncells, _SecTCache(0, false)
    )
end

# `_NK_RECUR_GATHER` (mirrors `_eval_recur_gather`): each subscript evaluated and
# range-checked in dimension order, the later ones not evaluated once one is out
# of the frame; then the read is served only from a cell whose sweep position is
# before the current one, `c`.
function _cg_recur_gather(ctx::_CGCtx, kc::_CGScalarCtx, nd::_Node)
    rg = nd.payload::_RecurGather
    cv = get(kc.loops, rg.cur, nothing)
    cv === nothing && throw(_CodegenDecline(:recur_cursor_out_of_scope))
    ni = get(task_local_storage(), :ess_recur_nest, nothing)
    if ni isa _RecurNest && ni.cur === rg.cur
        direct = _cg_recur_gather_nest(ctx, ni, nd, rg, cv)
        if direct !== nothing
            ni.nfast[] += 1
            return direct
        end
        ni.nslow[] += 1
    end
    rgv = _cg_name(ctx, "rga")
    base = _cg_geo!(ctx, rg.base, (rg, :base))
    inner = _cg_recur_gather_dim(ctx, kc, nd, rg, rgv, cv, 1, Any[0], Any[base], Symbol[])
    return Expr(:let, Expr(:block, :($rgv = $(_cg_tab!(ctx, rg)))), Expr(:block, inner))
end

function _cg_recur_gather_dim(
        ctx::_CGCtx, kc::_CGScalarCtx, nd::_Node, rg::_RecurGather,
        rgv::Symbol, cv::Symbol, d::Int, ord::Vector{Any},
        slot::Vector{Any}, subs::Vector{Symbol}
    )
    children = nd.children
    if d > length(children)
        return :(
            $(_cg_foldl(:+, ord)) < $cv ? u[$(_cg_foldl(:+, slot))] :
                _recur_unavailable_at($rgv, $cv, Int[$(subs...)])
        )
    end
    sd = _cg_name(ctx, "rgs")
    lo = _cg_geo!(ctx, rg.lo[d], (rg.lo, d))
    hi = _cg_geo!(ctx, rg.lo[d] + rg.dims[d] - 1, (rg, :hi, d))
    w = _cg_geo!(ctx, rg.sweep_w[d], (rg.sweep_w, d), true)
    st = _cg_geo!(ctx, rg.strides[d], (rg.strides, d), true)
    nsubs = vcat(subs, sd)
    nxt = _cg_recur_gather_dim(
        ctx, kc, nd, rg, rgv, cv, d + 1,
        push!(copy(ord), :(($sd - $lo) * $w)),
        push!(copy(slot), :(($sd - $lo) * $st)), nsubs
    )
    return Expr(
        :let,
        Expr(:block, :($sd = round(Int, $(_cg_emit(ctx, kc, children[d]))))),
        Expr(
            :block, :(
                ($lo <= $sd <= $hi) ? $nxt :
                    _recur_unavailable_at($rgv, $cv, Int[$(nsubs...)])
            )
        )
    )
end
