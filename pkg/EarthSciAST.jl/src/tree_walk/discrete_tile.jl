# Opt-in tiling for a private, state-independent set of discrete caches.
# Require a direct same-lane index in every tiled read. Anything depending
# on absolute position (including native-grid offsets) stays on the full grid,
# as do its ancestors. The original compiler still builds all the fill kernels.

# Returns false on unrecognised indexing, nested iteration over the tile
# variable, or any use of its value except as the matching producer index.
function _tile_local_read(x, axis, positions)
    if x isa VarExpr
        return x.name != axis && !haskey(positions, x.name)
    end
    x isa OpExpr || return true
    if x.op == "index" && !isempty(x.args) && x.args[1] isa VarExpr
        src = x.args[1].name
        pos = get(positions, src, 0)
        if pos > 0
            length(x.args) > pos || return false
            lane = x.args[1 + pos]
            lane isa VarExpr && lane.name == axis || return false
            return all(i -> i == 1 + pos || _tile_local_read(x.args[i], axis, positions),
                       2:length(x.args))
        end
    end
    haskey(_ranges_dict(x), axis) && return false
    ok = true
    foreach_child(x) do child
        ok && (ok = _tile_local_read(child, axis, positions))
    end
    return ok
end

function _discrete_tile_plan(model, order, defs, resolved)
    width = parse(Int, get(ENV, "ESS_DISCRETE_TILE_WIDTH", "0"))
    width > 0 || return nothing
    axis = get(ENV, "ESS_DISCRETE_TILE_AXIS", "")
    keep = get(ENV, "ESS_DISCRETE_TILE_OUTPUT", "")
    (isempty(axis) || isempty(keep)) && return nothing
    targets = Set(n for n in order if startswith(n, keep))
    isempty(targets) && return nothing
    positions = Dict{String, Int}()
    lengths = Dict{String, Int}()
    for n in order
        def = defs[n]
        def isa OpExpr || return nothing
        pos = findfirst(==(axis), _output_idx_strings(def))
        pos === nothing && continue
        rng = _expand_int_range(_ranges_dict(def)[axis])
        rng == 1:length(rng) || return nothing
        positions[n] = pos
        lengths[n] = length(rng)
    end
    all(n -> haskey(positions,n), targets) || return nothing
    rows = lengths[first(targets)]
    rows > width && all(==(rows), values(lengths)) || return nothing
    deps = Dict{String, Set{String}}()
    local_vars = Set{String}()
    for n in order
        r = isempty(resolved) ? defs[n] : _sub_preserving(defs[n], resolved)
        deps[n] = intersect(_referenced_var_names(r), keys(defs))
        delete!(deps[n], n)
        haskey(positions,n) || continue
        r isa OpExpr && r.expr_body !== nothing || continue
        r.filter === nothing && r.join === nothing && r.key === nothing || continue
        _tile_local_read(r.expr_body, axis, positions) && push!(local_vars, n)
    end
    # Only ancestors of the requested outputs participate. A nonlocal
    # consumer forces all of its input computations onto the full grid.
    active = copy(targets)
    for n in Iterators.reverse(order)
        n in active && union!(active, deps[n])
    end
    intersect!(local_vars, active)
    for n in Iterators.reverse(order)
        n in local_vars || setdiff!(local_vars, deps[n])
    end
    issubset(targets, local_vars) || return nothing
    # Publish full-size outputs for every reader outside the region, including
    # non-discrete equations. Internal caches are private to the tile loop.
    exports = copy(targets)
    for eq in model.equations
        eq.lhs isa VarExpr && eq.lhs.name in local_vars && continue
        union!(exports, intersect(_referenced_var_names(eq.rhs), local_vars))
        union!(exports, intersect(_referenced_var_names(eq.lhs), local_vars))
    end
    for eq in something(model.initialization_equations, ())
        union!(exports, intersect(_referenced_var_names(eq.rhs), local_vars))
    end
    prefix = get(ENV, "ESS_DISCRETE_PACK_OUTPUT", "")
    if !isempty(prefix)
        inner = get(ENV, "ESS_DISCRETE_PACK_INNER", "")
        plan = _guarded_tile_plan(order, defs, resolved, deps, local_vars, exports,
                                  positions, axis, width, rows, prefix, inner)
        plan === nothing || return plan
        println("DISCRETE_PACK declined for prefix $prefix")
    end
    inputs = Set{String}()
    small = copy(defs)
    for n in local_vars
        for dep in deps[n]
            haskey(positions,dep) && !(dep in local_vars) && push!(inputs,dep)
        end
        r = defs[n]
        ranges = copy(_ranges_dict(r))
        ranges[axis] = Any[1,width]
        small[n] = reconstruct(r; ranges)
    end
    pre = filter(n -> !(n in local_vars), order)
    tiles = filter(in(local_vars), order)
    return (;width, rows, positions, inputs, exports, local_vars, small,
            order = vcat(pre,tiles), before = length(pre), packing = nothing)
end

struct _TileBuffer
    grid::Vector{Float64}
    tile::Vector{Float64}
    stride::Int
    outer::Int
end

function _tile_buffer(grid, tile, pos, rows, width)
    dims = size(grid)
    @assert size(grid,pos) == rows && size(tile,pos) == width
    @assert all(d -> d == pos || size(tile,d) == dims[d], eachindex(dims))
    return _TileBuffer(vec(grid),vec(tile),prod(dims[1:(pos-1)]),prod(dims[(pos+1):end]))
end

# All indices stay column-major. The final short tile repeats its last
# actual row in the unused lanes. Only valid rows are copied out.
function _copy_tile!(x::_TileBuffer, start, rows, width, n, load)
    s = x.stride
    for k in 0:(x.outer - 1)
        a = (k * rows + start - 1) * s + 1
        b = k * width * s + 1
        if load
            copyto!(x.tile,b,x.grid,a,n*s)
            for i in n:(width-1)
                copyto!(x.tile,b+i*s,x.grid,a+(n-1)*s,s)
            end
        else
            copyto!(x.grid,a,x.tile,b,n*s)
        end
    end
    return nothing
end

function _tile_storage(plan, caches, pgather)
    local_pg = copy(pgather)
    reads = _TileBuffer[]
    writes = _TileBuffer[]
    for key in plan.inputs
        pos = plan.positions[key]
        full = caches[key]
        shape = collect(size(full))
        shape[pos] = plan.width
        scratch = zeros(Float64,shape...)
        local_pg[key] = _PGatherArray(vec(scratch),shape,true)
        push!(reads,_tile_buffer(full,scratch,pos,plan.rows,plan.width))
    end
    for key in plan.local_vars
        if key in plan.exports
            pos = plan.positions[key]
            scratch = caches[key]
            shape = collect(size(scratch))
            shape[pos] = plan.rows
            full = zeros(Float64,shape...)
            pgather[key] = _PGatherArray(vec(full),shape,true)
            push!(writes,_tile_buffer(full,scratch,pos,plan.rows,plan.width))
        else
            delete!(pgather,key)
        end
    end
    println("DISCRETE_TILE rows=$(plan.rows) width=$(plan.width) tiled=$(length(plan.local_vars)) inputs=$(length(reads)) outputs=$(length(writes))")
    packing = plan.packing === nothing ? nothing : _tile_pack_storage(plan, caches)
    return local_pg, (; reads, writes, packing, before=plan.before, rows=plan.rows, width=plan.width)
end

function _tile_fills!(storage, fills, q, timing)
    (;before, rows, width, reads, writes) = storage
    for i in 1:before
        t0 = timing === nothing ? UInt64(0) : time_ns()
        fills[i](q)
        timing === nothing || (timing[i] += (time_ns()-t0)*1e-9)
    end
    storage.packing === nothing || return _packed_fills!(storage, fills, q, timing)
    for start in 1:width:rows
        n = min(width, rows-start+1)
        for item in reads
            _copy_tile!(item,start,rows,width,n,true)
        end
        for i in (before+1):length(fills)
            t0 = timing === nothing ? UInt64(0) : time_ns()
            fills[i](q)
            timing === nothing || (timing[i] += (time_ns()-t0)*1e-9)
        end
        for item in writes
            _copy_tile!(item,start,rows,width,n,false)
        end
    end
    return nothing
end

include("discrete_pack.jl")
