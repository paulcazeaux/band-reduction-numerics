# Plain-text tables for the figure data: one header line, tab-separated columns.
#
# The data directory is output/data unless the environment variable BANDRED_DATADIR is set
# (e.g. output/data_kz0.4 for a parameter variant). Existing files are never overwritten:
# saving to an existing file is an error, except for tables explicitly marked `overwrite=true`
# (merged tables rebuilt from per-run files that are kept alongside them).
using DelimitedFiles

const DATADIR = let d = get(ENV, "BANDRED_DATADIR", "")
  isempty(d) ? joinpath(@__DIR__, "..", "output", "data") : abspath(d)
end

function target(name::AbstractString, overwrite::Bool; dir=DATADIR)
  isdir(dir) || mkpath(dir)
  path = joinpath(dir, name * ".tsv")
  !overwrite && isfile(path) &&
    error("refusing to overwrite existing data file $path (remove it by hand, or use another BANDRED_DATADIR)")
  return path
end

"Writes columns (equal-length vectors) under the given header names to <DATADIR>/<name>.tsv."
function save_table(name::AbstractString, header::Vector{String}, cols::AbstractVector...; overwrite::Bool=false)
  open(target(name, overwrite), "w") do io
    println(io, join(header, '\t'))
    writedlm(io, hcat(cols...), '\t')
  end
end

"Writes a matrix (no header) to <DATADIR>/<name>.tsv."
save_matrix(name::AbstractString, M::AbstractMatrix; overwrite::Bool=false) =
  writedlm(target(name, overwrite), M, '\t')

"Reads a table written by save_table as a Dict(column name => vector)."
function load_table(name::AbstractString; dir=DATADIR)
  M, h = readdlm(joinpath(dir, name * ".tsv"), '\t', Float64; header=true)
  return Dict(String(h[j]) => M[:, j] for j in eachindex(h))
end

load_matrix(name::AbstractString; dir=DATADIR) = readdlm(joinpath(dir, name * ".tsv"), '\t', Float64)
