# Rates up to p = 3 (Section SM5.2, Figure SM1) for the Kekulé vortex scattering of Section 4.3
# (setup A2, kekule_scatter_setup.jl, environment in run_all.sh). In the Dirac sector S₁ = 0,
# so 𝒢 = P + O(δ⁴), ℍ₁ = P₀𝐇₁P₀ (trigonal warping) and ℍ₂ = P₀𝐇₂P₀ (Remark rem:rH_expansion):
# the p = 2 construction of Theorem prop:rH is the reduced model c3 of kekule_conv.jl (its errors,
# with c1p2 and c2, are in output/data_kekule_A2_conv). New here, against the lattice run from the
# order-3 dressed datum Π^δφ₀ = (P₀ + δ²S₂ + δ³S₃)φ₀ (Lemma lem:Pi_S):
#   rH3   (P + δ²S₂ + δ³S₃) e^{-iT(ℍ₀ + δℍ₁ + δ²ℍ₂)} φ₀
#   c2p3  def:single, band-adapted data, p = 3
# plus rH2 (p = 2, vs the order-2 dressed run) at δ = 1/8 as a check against c3.
#
#   KEK_*=... BANDRED_DATADIR=output/data_sm julia --project=. -t auto scripts/sm_rates_kekule.jl  (see run_all.sh)

include(joinpath(@__DIR__, "kekule_scatter_setup.jl"))
include(joinpath(@__DIR__, "..", "src", "Constructions.jl"))
using .Constructions

Ts = collect(0.0:1.0:envf("KEK_TMAX", 9.0))
δs = [1/8, 1/16, 1/32, 1/64]
foreach(δ -> HoneycombTorus(g, δ), δs)

s0 = findfirst(E -> abs(E) < 1e-8, m.E)
ashs = [Kekule.ash(m, ℓ) for ℓ in eachindex(m.E)]
M = ReducedModel((i, u) -> Kekule.apply_b(m, g, i, u), (ℓ, u) -> Kekule.pointwise(m.P[ℓ], u),
                 (ℓ, u) -> Kekule.pointwise(ashs[ℓ], u), m.E)
fnorm(u) = Kekule.field_norm(g, u)
let u = M.P(s0, randn(ComplexF64, length(φ₀)))
  r = fnorm(S1(M, s0, u)) / fnorm(u)
  @printf("Dirac sector: |S₁u|/|u| = %.1e (expected 0)\n", r)
  r < 1e-12 || error("S₁ ≠ 0 in the Dirac sector")
end

@time ctx_ada, st_ada = sector_states(m, g, φ₀, Ts; adapted=true)

relerr(a, b) = norm(a - b) / norm(b)
for δ in δs
  n = round(Int, 1/δ)
  tab = "sm_rates_kekule_$n"
  isfile(joinpath(DATADIR, tab * ".tsv")) && (println("δ = 1/$n: done, skipping"); continue)
  t0 = time()
  h = HoneycombTorus(g, δ)
  H = lattice_hamiltonian(m, h)
  d3 = slaving3(M, s0, φ₀, δ)
  dd = fnorm(d3 .- reconstruct_fields(ctx_ada, st_ada, 1, 0.0, δ, 3)) / fnorm(φ₀)
  dd < 1e-10 || error("order-3 dressed datum mismatch: $dd")
  ψ3 = Kekule.micro_evolve(H, to_lattice(g, h, d3), Ts ./ δ)
  w3 = hermitian_flow(rH_generator(M, s0, δ; p=3), rH_datum(M, s0, φ₀, δ; p=3), Ts)
  rH3 = [relerr(to_lattice(g, h, rH_field(M, s0, w3[k], T, δ; p=3)), ψ3[k]) for (k, T) in enumerate(Ts)]
  c2p3 = [relerr(to_lattice(g, h, reconstruct_fields(ctx_ada, st_ada, k, T, δ, 3)), ψ3[k]) for (k, T) in enumerate(Ts)]
  rH2 = fill(NaN, length(Ts))
  if n == 8
    # check: the p = 2 construction of prop:rH is c3 (S₁ = 0); compare with output/data_kekule_A2_conv
    d2 = slaving(M, s0, φ₀, δ)
    ψ2 = Kekule.micro_evolve(H, to_lattice(g, h, d2), Ts ./ δ)
    w2 = hermitian_flow(rH_generator(M, s0, δ; p=2), rH_datum(M, s0, φ₀, δ; p=2), Ts)
    rH2 = [relerr(to_lattice(g, h, rH_field(M, s0, w2[k], T, δ; p=2)), ψ2[k]) for (k, T) in enumerate(Ts)]
  end
  @printf("δ = 1/%-3d %d sites, %.0f s\n", n, size(H, 1), time() - t0)
  for (k, T) in enumerate(Ts)
    T in (1.0, 3.0, 6.0, 9.0) && @printf("   T = %3.0f  rH3 %.2e  c2p3 %.2e  rH2 %.2e\n", T, rH3[k], c2p3[k], rH2[k])
  end
  save_table(tab, ["T", "rH3", "c2p3", "rH2"], Ts, rH3, c2p3, rH2)
end
