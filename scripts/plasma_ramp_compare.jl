# Full vs reduced model for the plasma ramp: sector-resolved relative errors of the p = 2
# construction at T = 0, 6, …, 36 for several δ, and snapshots of both at δ = 1/64. The errors with
# prescribed data are the reference curves of Section SM5.6, Figure SM5.
# The macroscopic solution does not depend on δ and is computed once.
#
#   PLASMA_KZ=0.4 PLASMA_OMAX=1.2 BANDRED_DATADIR=output/data_kz0.4 julia --project=. -t auto scripts/plasma_ramp_compare.jl

include(joinpath(@__DIR__, "plasma_ramp_setup.jl"))

Ts = collect(0.0:6.0:36.0)
Tsnap = [12.0, 24.0, 36.0]
δs = [1/32, 1/64, 1/128]
δsnap = 1/64

groups = [("main", [s]), ("minus", [sm]), ("zero", [s0]), ("RL", RL)]
Pg(ls, u) = sum(P(ℓ, u) for ℓ in ls)

@time S_pre = sector_solution(m, g, φ₀, Ts)
@time S_ada = sector_solution(m, g, φ₀, Ts; seeds=:none)

relerr(a, b) = (nb = field_norm(g, b); nb == 0 ? NaN : field_norm(g, a) / nb)
tablename(name, n) = "plasma_ramp_errors_$(name)_$n"

# One table per (data, δ), written as soon as it is computed and skipped on rerun, so that an
# interrupted run can be resumed. δ = 1/128 (the slowest) comes last.
for δ in δs
  n = round(Int, 1/δ)
  for (name, S, adapted) in (("prescribed", S_pre, false), ("adapted", S_ada, true))
    adapted && δ < 1/64 && continue                      # the band-adapted run is only needed for the figure
    need_snap = δ == δsnap && !isfile(joinpath(DATADIR, @sprintf("plasma_cmp_%s_T%02d_RL_reduced.tsv", name, round(Int, Tsnap[end]))))
    isfile(joinpath(DATADIR, tablename(name, n) * ".tsv")) && !need_snap && (println("δ = 1/$n, $name: done, skipping"); continue)
    U0 = adapted ? dressed_data(m, S[1], δ) : φ₀
    t0 = time()
    U = micro_evolve(m, g, δ, U0, Ts)
    @printf("δ = 1/%d, %s: %.0f s\n", n, name, time() - t0)
    cols, header = Any[Ts], ["T"]
    for (gname, ls) in groups
      e = [relerr(Pg(ls, U[k] .- reconstruct(m, S[k], δ, 2)), Pg(ls, U[k])) for k in eachindex(Ts)]
      push!(cols, e); push!(header, gname)
      @printf("   %-6s rel. error: %s\n", gname, join((@sprintf("%.2e", x) for x in e), " "))
    end
    total = [relerr(U[k] .- reconstruct(m, S[k], δ, 2), U[k]) for k in eachindex(Ts)]
    push!(cols, total); push!(header, "total")
    @printf("   total  rel. error: %s\n", join((@sprintf("%.2e", x) for x in total), " "))
    save_table(tablename(name, n), header, cols...)
    if δ == δsnap
      for T in Tsnap
        k = findfirst(==(T), Ts)
        Ũ = reconstruct(m, S[k], δ, 2)
        for (gname, ls) in groups
          save_matrix(@sprintf("plasma_cmp_%s_T%02d_%s_full", name, round(Int, T), gname), reshape(amp(Pg(ls, U[k])), N, N))
          save_matrix(@sprintf("plasma_cmp_%s_T%02d_%s_reduced", name, round(Int, T), gname), reshape(amp(Pg(ls, Ũ)), N, N))
        end
      end
    end
  end
end

# Merge into one table
cols, header = Any[Ts], ["T"]
for δ in δs, name in ("prescribed", "adapted")
  n = round(Int, 1/δ)
  isfile(joinpath(DATADIR, tablename(name, n) * ".tsv")) || continue
  t = load_table(tablename(name, n))
  for gname in vcat(first.(groups), "total")
    push!(cols, t[gname]); push!(header, "$(name)_$(gname)_$n")
  end
end
save_table("plasma_ramp_errors", header, cols...; overwrite=true)
save_table("plasma_cmp_x", ["X"], g.X1[:, 1]; overwrite=true)
