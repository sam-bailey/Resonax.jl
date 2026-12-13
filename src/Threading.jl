# Work on all Julia threads. Start Julia with `--threads=auto` (or `-t N`) to use them;
# with one thread these helpers run the work in order on the calling task.
#
# Each call of `f` must write only to its own outputs. The results do not depend on
# the number of threads.

# Call `f(r)` for contiguous ranges `r` that cover `1:n`. Each range has at least
# `min_chunk` items; small `n` runs as one range.
function _foreach_chunk(f, n::Integer; min_chunk::Integer = 16)
    n_chunks = min(2 * Threads.nthreads(), cld(n, min_chunk))
    if Threads.nthreads() == 1 || n_chunks <= 1
        n > 0 && f(1:n)
        return nothing
    end
    edges = round.(Int, range(0, n; length = n_chunks + 1))
    @sync for c in 1:n_chunks
        r = (edges[c] + 1):edges[c + 1]
        Threads.@spawn f(r)
    end
    return nothing
end

# Call `f(i)` for each `i` in `order`, as separate tasks. Put the largest items first,
# so that the threads finish at about the same time.
function _foreach_task(f, order::AbstractVector{<:Integer})
    if Threads.nthreads() == 1 || length(order) <= 1
        foreach(f, order)
        return nothing
    end
    @sync for i in order
        Threads.@spawn f(i)
    end
    return nothing
end
