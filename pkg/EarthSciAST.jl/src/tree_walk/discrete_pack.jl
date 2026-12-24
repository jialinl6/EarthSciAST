# An optional refinement of private discrete tiles. Look for a frontier of
# arrays whose definitions explicitly select +0.0 under a common predicate
# on two adjacent lane indices. The generated numerical kernels are unchanged.
# Only the independent ancestors of those arrays can run on packed lanes.
# Consumers of the scattered values continue to use their original layout.

function _tile_zero_guard(r, inner, axis)
    x = r.expr_body
    x isa OpExpr && x.op == "ifelse" && length(x.args) == 3 || return nothing
    check, zero_value, _ = x.args
    zero_value isa Union{NumExpr, IntExpr} && isequal(Float64(zero_value.value), 0.0) ||
        return nothing
    check isa OpExpr && check.op == ">" && length(check.args) == 2 || return nothing
    ref, cutoff = check.args
    cutoff isa Union{NumExpr, IntExpr} || return nothing
    ref isa OpExpr && ref.op == "index" && length(ref.args) == 3 || return nothing
    src, i, j = ref.args
    src isa VarExpr && i isa VarExpr && j isa VarExpr || return nothing
    i.name == inner && j.name == axis || return nothing
    return (src.name, Float64(cutoff.value))
end

function _guarded_tile_plan(order, defs, resolved, deps, local_vars, exports,
                            positions, axis, width, rows, prefix, inner)
    inner != axis && !isempty(inner) || return nothing
    boundary = Set(n for n in order if startswith(n, prefix))
    !isempty(boundary) && issubset(boundary, local_vars) || return nothing
    resolved_def(n) = isempty(resolved) ? defs[n] : _sub_preserving(defs[n], resolved)
    guard = _tile_zero_guard(resolved_def(first(boundary)), inner, axis)
    guard === nothing && return nothing
    all(n -> isequal(_tile_zero_guard(resolved_def(n), inner, axis), guard), boundary) ||
        return nothing
    mask, threshold = guard
    haskey(defs, mask) && isfinite(threshold) || return nothing
    _output_idx_strings(defs[mask]) == [inner, axis] || return nothing
    lanes = _expand_int_range(_ranges_dict(defs[mask])[inner])
    cols = length(lanes)
    cols > 0 && lanes == 1:cols || return nothing

    # Require adjacent axes in all moved buffers. Any absolute-coordinate
    # reader or independent external consumer keeps its inputs full-sized.
    innerpos = Dict{String, Int}()
    for (key, pos) in positions
        pos > 1 && _output_idx_strings(defs[key])[pos-1] == inner || continue
        _expand_int_range(_ranges_dict(defs[key])[inner]) == lanes || continue
        innerpos[key] = pos - 1
    end
    post = Set{String}()
    for key in order
        if !isdisjoint(deps[key], boundary) || !isdisjoint(deps[key], post)
            key in boundary && return nothing
            push!(post, key)
        end
    end
    mask in post && return nothing
    region = copy(boundary)
    for key in Iterators.reverse(order)
        key in region && union!(region, deps[key])
    end
    intersect!(region, local_vars)
    delete!(region, mask)
    for key in Iterators.reverse(order)
        key in post && continue
        if key in region
            r = resolved_def(key)
            if !haskey(innerpos, key) || r.regions !== nothing || r.values !== nothing ||
                !_tile_local_read(r.expr_body, inner, innerpos) ||
                any(d -> haskey(positions, d) && !haskey(innerpos, d), deps[key])
                delete!(region, key)
            end
        end
        key in region || setdiff!(region, deps[key])
    end
    issubset(boundary, region) || return nothing
    # All edges leaving the region must have a proven zero on excluded lanes.
    issubset(intersect(exports, region), boundary) || return nothing
    for key in post
        issubset(intersect(deps[key], region), boundary) || return nothing
    end
    inputs = Set{String}()
    small = copy(defs)
    for key in region
        for dep in deps[key]
            haskey(positions, dep) && !(dep in region) && push!(inputs, dep)
        end
        ranges = copy(_ranges_dict(defs[key]))
        ranges[axis] = Any[1, width]
        small[key] = reconstruct(defs[key]; ranges)
    end
    pre = filter(k -> !(k in region || k in post), order)
    tiles = filter(in(region), order)
    after = filter(in(post), order)
    packing = (; mask, threshold, cols, last = length(pre) + length(tiles))
    return (; width, rows, positions, inputs, exports = boundary, local_vars = region,
            small, order = vcat(pre, tiles, after), before = length(pre), packing)
end

function _tile_pack_storage(plan, caches)
    (; mask, threshold, cols, last) = plan.packing
    @assert size(caches[mask]) == (cols, plan.rows)
    ids = Vector{Int}(undef, cols * plan.rows)
    report = get(ENV, "ESS_DISCRETE_PACK_REPORT", "") == "1"
    println("DISCRETE_PACK mask=$mask columns=$cols rows=$(plan.rows) width=$(plan.width) guarded=$(length(plan.exports))")
    return (; mask = vec(caches[mask]), threshold, cols, last, ids, report)
end

# The paired indices are contiguous in each input/output. Copy adjacent
# runs together. The last tile repeats its final real lane for unused slots.
function _copy_packed!(buf::_TileBuffer, ids, first, count, capacity, cols, load)
    s = div(buf.stride, cols)
    for outer in 0:(buf.outer - 1)
        grid_base = outer * length(ids)
        tile_base = outer * capacity
        k = 0
        while k < count
            idx = ids[first + k]
            n = 1
            while k + n < count && ids[first + k + n] == idx + n
                n += 1
            end
            a = (grid_base + idx - 1) * s + 1
            b = (tile_base + k) * s + 1
            if load
                copyto!(buf.tile, b, buf.grid, a, n*s)
            else
                copyto!(buf.grid, a, buf.tile, b, n*s)
            end
            k += n
        end
        if load && count < capacity
            a = (grid_base + ids[first + count - 1] - 1) * s + 1
            for lane in count:(capacity-1)
                copyto!(buf.tile, (tile_base + lane)*s + 1, buf.grid, a, s)
            end
        end
    end
    return nothing
end

function _packed_fills!(storage, fills, q, timing)
    (; before, width, reads, writes) = storage
    (; mask, threshold, cols, last, ids, report) = storage.packing
    active = 0
    for i in eachindex(mask)
        if !(mask[i] > threshold)
            active += 1
            ids[active] = i
        end
    end
    if active < length(mask)
        for item in writes
            fill!(item.grid, 0.0)
        end
    end
    capacity = cols * width
    report && println("PACK_LANES active=$active total=$(length(mask)) tiles=$(cld(active,capacity))")
    for start in 1:capacity:active
        n = min(capacity, active - start + 1)
        for item in reads
            _copy_packed!(item, ids, start, n, capacity, cols, true)
        end
        for i in (before+1):last
            t0 = timing === nothing ? UInt64(0) : time_ns()
            fills[i](q)
            timing === nothing || (timing[i] += (time_ns() - t0)*1e-9)
        end
        for item in writes
            _copy_packed!(item, ids, start, n, capacity, cols, false)
        end
    end
    for i in (last+1):length(fills)
        t0 = timing === nothing ? UInt64(0) : time_ns()
        fills[i](q)
        timing === nothing || (timing[i] += (time_ns() - t0)*1e-9)
    end
    return nothing
end
