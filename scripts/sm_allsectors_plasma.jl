# Prescribed data seen as data in all sectors (Remark rem:all_sectors; Section SM5.6, Figure SM5):
# plasma ramp of plasma_ramp_setup.jl (PLASMA_KZ=0.4 PLASMA_OMAX=1.2), datum φ₀ on the
# upper branch of the ω₋ sector. With u = (I + Σ_ℓ S^ℓ)⁻¹φ₀ (Neumann series), every sector ℓ is
# evolved by its own effective Hamiltonian ℍ̃^ℓ (order p = SM_PORD) from 𝒢^{1/2}P_ℓu, and
#   Ũ(T) = Σ_ℓ e^{-iE_ℓT/δ}(P_ℓ + S^ℓ)𝒢_ℓ^{-1/2} w_ℓ(T).
# The O(δ) packets seeded in the other sectors (mechanism M2) thus have their own effective dynamics.
# Per-group relative L² errors against the microscopic run from φ₀, at the times of
# plasma_ramp_compare.jl (whose errors for the prescribed construction p = 2 are in output/data_kz0.4:
# plasma_ramp_errors_prescribed_n):
#   main (ω₋), minus (−ω₋), zero, RL (±ω_R, ±ω_L+), total;
# plus, at δ = 1/64, amplitude snapshots per group (microscopic and all-sector construction).
# SM_PORD=3 (tables tagged _p3, used in the paper): order p = 3; for the ramp, ℍ₂ of the main sector is large (small gap
# between ω₋ and ω_R), and at p = 2 its neglect dominates the main-sector error over T ≤ 36.
#
#   SM_PORD=3 PLASMA_KZ=0.4 PLASMA_OMAX=1.2 BANDRED_DATADIR=output/data_sm julia --project=. -t auto scripts/sm_allsectors_plasma.jl

include(joinpath(@__DIR__, "plasma_ramp_setup.jl"))
include(joinpath(@__DIR__, "..", "src", "Constructions.jl"))
using .Constructions

Ts = collect(0.0:6.0:36.0)
Tsnap = [12.0, 24.0, 36.0]
δs = [1/32, 1/64, 1/128]
δsnap = 1/64
pord = parse(Int, get(ENV, "SM_PORD", "2"))     # order of the construction (2 or 3)
tag = pord == 2 ? "" : "_p$pord"
groups = [("main", [s]), ("minus", [sm]), ("zero", [s0]), ("RL", RL)]
Pg(ls, u) = sum(P(ℓ, u) for ℓ in ls)
relerr(a, b) = (nb = field_norm(g, b); nb < 1e-12 ? NaN : field_norm(g, a) / nb)
ashs = [Plasma.ash(m, ℓ) for ℓ in eachindex(m.E)]
M = ReducedModel((i, u) -> i == 0 ? H0(u) : zero(u), P, (ℓ, u) -> Plasma.pointwise(ashs[ℓ], g, u), m.E)

for δ in δs
  n = round(Int, 1/δ)
  tab = "sm_allsectors_plasma$(tag)_$n"
  isfile(joinpath(DATADIR, tab * ".tsv")) && (println("δ = 1/$n: done, skipping"); continue)
  t0 = time()
  u = allsector_datum(M, φ₀, δ; p=pord)
  back = sum(P(ℓ, u) .+ Sop(M, ℓ, u, δ, pord) for ℓ in eachindex(m.E))
  @printf("δ = 1/%d: Neumann datum, |Σ(P+S)u − φ₀|/|φ₀| = %.1e; seed norms %s\n", n,
          field_norm(g, back .- φ₀) / field_norm(g, φ₀),
          join([@sprintf("%+.2f: %.1e", m.E[ℓ], field_norm(g, P(ℓ, u))) for ℓ in eachindex(m.E)], ", "))
  ws = [hermitian_flow(rH_generator(M, ℓ, δ; p=pord), rH_datum(M, ℓ, u, δ; p=pord), Ts) for ℓ in eachindex(m.E)]
  Ũ = [sum(rH_field(M, ℓ, ws[ℓ][k], T, δ; p=pord) for ℓ in eachindex(m.E)) for (k, T) in enumerate(Ts)]
  U = micro_evolve(m, g, δ, φ₀, Ts)
  cols, header = Any[Ts], ["T"]
  for (gname, ls) in groups
    e = [relerr(Pg(ls, U[k] .- Ũ[k]), Pg(ls, U[k])) for k in eachindex(Ts)]
    push!(cols, e); push!(header, gname)
    @printf("   %-6s rel. error: %s\n", gname, join((@sprintf("%.2e", x) for x in e), " "))
  end
  push!(cols, [relerr(U[k] .- Ũ[k], U[k]) for k in eachindex(Ts)]); push!(header, "total")
  @printf("δ = 1/%-3d %.0f s\n", n, time() - t0)
  save_table(tab, header, cols...)
  if δ == δsnap
    for T in Tsnap
      k = findfirst(==(T), Ts)
      for (gname, ls) in groups
        save_matrix(@sprintf("sm_allsectors_plasma%s_T%02d_%s_full", tag, round(Int, T), gname), reshape(amp(Pg(ls, U[k])), N, N))
        save_matrix(@sprintf("sm_allsectors_plasma%s_T%02d_%s_reduced", tag, round(Int, T), gname), reshape(amp(Pg(ls, Ũ[k])), N, N))
      end
    end
    save_table("sm_allsectors_plasma_x", ["X"], g.X1[:, 1]; overwrite=true)
  end
end
