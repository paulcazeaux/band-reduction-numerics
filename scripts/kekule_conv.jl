# Convergence of the three constructions for a Dirac packet scattering off a Kekulé vortex
# (Section 4.3, Figure 2), setup A2 of kekule_scatter_setup.jl (environment in run_all.sh).
# Relative ℓ² errors on the lattice at every T:
#   c1p1, c1p2, c1p3  thm:main_higher_order, prescribed data, p = 1, 2, 3  (vs the prescribed-data run)
#   c2                def:single, band-adapted data, p = 2                 (vs the dressed-data run)
#   c3                resummed H_{00} + δ𝒦^{(1)}_0 with the slaving map    (vs the dressed-data run)
# 𝒦^{(1)}_0 = P₀H₁P₀ is the trigonal warping (S₁ = 0 since b₀P₀ has no E_± component).
# One table per δ, skipped on rerun.
#
#   KEK_*=... BANDRED_DATADIR=output/data_kekule_A2_conv julia --project=. -t auto scripts/kekule_conv.jl  (see run_all.sh)

include(joinpath(@__DIR__, "kekule_scatter_setup.jl"))
include(joinpath(@__DIR__, "..", "src", "Constructions.jl"))
using .Constructions

Ts = collect(0.0:1.0:envf("KEK_TMAX", 9.0))
δs = [1/8, 1/16, 1/32, 1/64]
foreach(δ -> HoneycombTorus(g, δ), δs)       # fail fast if the torus is not commensurate for some δ

s0 = findfirst(E -> abs(E) < 1e-8, m.E)
ashs = [Kekule.ash(m, ℓ) for ℓ in eachindex(m.E)]
M = ReducedModel((i, u) -> Kekule.apply_b(m, g, i, u), (ℓ, u) -> Kekule.pointwise(m.P[ℓ], u),
                 (ℓ, u) -> Kekule.pointwise(ashs[ℓ], u), m.E)

@time ctx_pre, st_pre = sector_states(m, g, φ₀, Ts)
@time ctx_ada, st_ada = sector_states(m, g, φ₀, Ts; adapted=true)

save_table("kekule_conv_params", ["Delta0", "w", "winding", "zeta0", "sigma", "X0", "b", "R", "L1", "L2", "N1", "N2"],
           [Δ₀], [w], [wind], [ζ₀[1]], [σ], [X0[1]], [X0[2]], [R], [L[1]], [L[2]], [N[1]], [N[2]]; overwrite=true)

relerr(a, b) = norm(a - b) / norm(b)
tablename(n) = "kekule_conv_errors_$n"
for δ in δs
  n = round(Int, 1/δ)
  isfile(joinpath(DATADIR, tablename(n) * ".tsv")) && (println("δ = 1/$n: done, skipping"); continue)
  t0 = time()
  h = HoneycombTorus(g, δ)
  H = lattice_hamiltonian(m, h)
  U_ada0 = slaving(M, s0, φ₀, δ)
  d = Kekule.field_norm(g, U_ada0 .- reconstruct_fields(ctx_ada, st_ada, 1, 0.0, δ, 2)) / Kekule.field_norm(g, φ₀)
  d < 1e-10 || error("dressed datum mismatch: $d")
  ψ_pre = Kekule.micro_evolve(H, to_lattice(g, h, φ₀), Ts ./ δ)
  ψ_ada = Kekule.micro_evolve(H, to_lattice(g, h, U_ada0), Ts ./ δ)
  ws = resummed_states(M, s0, φ₀, Ts, δ)
  e = zeros(length(Ts), 5)
  for (k, T) in enumerate(Ts)
    for q in 1:3
      e[k, q] = relerr(to_lattice(g, h, reconstruct_fields(ctx_pre, st_pre, k, T, δ, q)), ψ_pre[k])
    end
    e[k, 4] = relerr(to_lattice(g, h, reconstruct_fields(ctx_ada, st_ada, k, T, δ, 2)), ψ_ada[k])
    e[k, 5] = relerr(to_lattice(g, h, resummed_field(M, s0, ws[k], T, δ)), ψ_ada[k])
  end
  @printf("δ = 1/%-3d %d sites, %.0f s\n", n, size(H, 1), time() - t0)
  for (k, T) in enumerate(Ts)
    T in (1.0, 3.0, 6.0, 9.0) && @printf("   T = %3.0f  c1p1 %.2e  c1p2 %.2e  c1p3 %.2e  c2 %.2e  c3 %.2e\n", T, e[k, :]...)
  end
  save_table(tablename(n), ["T", "c1p1", "c1p2", "c1p3", "c2", "c3"], Ts, eachcol(e)...)
end
