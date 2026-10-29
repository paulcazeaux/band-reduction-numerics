# Kekulé vortex (Section 4.3, Figure 2): the Jackiw–Rossi zero mode of H_{00} as data, on the
# vortex and torus of setup A2 (kekule_scatter_setup.jl, environment in run_all.sh).
# Relative ℓ² errors on the lattice at every T:
#   c1p1, c1p2, c1p3  thm:main_higher_order, prescribed datum = zero mode, p = 1, 2, 3
#   c2                def:single, band-adapted (dressed) datum, p = 2
#   c3                reduced model H_{00} + δ𝒦^{(1)}_0 with the slaving map (same dressed datum)
# plus the weight of the lattice solution remaining on the zero mode, and, at δ = 1/32 and the
# last time, radial profiles of the Γ-sector amplitude: lattice (band-adapted run) vs the
# predicted O(δ²) admixture (P_±(P₀ + δS₁ + δ²S₂)w = δ²P_±S₂w, localized at the core).
#
#   KEK_*=... BANDRED_DATADIR=output/data_kekule_A2_zm julia --project=. -t auto scripts/kekule_zero_mode.jl  (see run_all.sh)

include(joinpath(@__DIR__, "kekule_scatter_setup.jl"))
include(joinpath(@__DIR__, "..", "src", "Constructions.jl"))
using .Constructions, KrylovKit

Ts = collect(0.0:1.0:9.0)
δs = [1/8, 1/16, 1/32, 1/64]
δprof = 1/32
foreach(δ -> HoneycombTorus(g, δ), δs)

s0 = findfirst(E -> abs(E) < 1e-8, m.E)
sΓ = [ℓ for ℓ in eachindex(m.E) if ℓ != s0]
ashs = [Kekule.ash(m, ℓ) for ℓ in eachindex(m.E)]
M = ReducedModel((i, u) -> Kekule.apply_b(m, g, i, u), (ℓ, u) -> Kekule.pointwise(m.P[ℓ], u),
                 (ℓ, u) -> Kekule.pointwise(ashs[ℓ], u), m.E)
P0 = m.P[s0]
H00(u) = Kekule.pointwise(P0, Kekule.apply_b(m, g, 0, Kekule.pointwise(P0, u)))
Pg(ls, u) = sum(Kekule.pointwise(m.P[ℓ], u) for ℓ in ls)
fnorm(u) = Kekule.field_norm(g, u)

# Zero mode by spectral filtering exp(-τH²) of a core-localized guess (as in kekule_vortex.jl)
X1, X2 = g.x[1] .* ones(1, N[2]), ones(N[1]) .* g.x[2]'
guess = Kekule.pointwise(P0, vec(ComplexF64[0, 1, 0.5im, 0, 0.4, -0.3] .* reshape(exp.(-(X1.^2 .+ X2.^2)/2), 1, :)))
zm, _ = exponentiate(u -> H00(H00(u)), -60.0, guess; ishermitian=true, tol=1e-12, krylovdim=60)
zm ./= fnorm(zm)
Ezm = real(dot(zm, H00(zm)) / dot(zm, zm))
res = fnorm(H00(zm) .- Ezm .* zm)
@printf("zero mode: ⟨H₀₀⟩ = %.2e, ‖H₀₀φ − ⟨H₀₀⟩φ‖ = %.2e, weight in |X| < 3: %.3f\n", Ezm, res,
        sum(abs2, reshape(zm, 6, N...)[:, (X1.^2 .+ X2.^2) .< 9]) / sum(abs2, zm))

@time ctx_pre, st_pre = sector_states(m, g, zm, Ts)
@time ctx_ada, st_ada = sector_states(m, g, zm, Ts; adapted=true)

save_table("kekule_zm_params", ["Delta0", "w", "R", "L1", "L2", "N1", "N2", "Ezm", "residual"],
           [Δ₀], [w], [R], [L[1]], [L[2]], [N[1]], [N[2]], [Ezm], [res]; overwrite=true)

relerr(a, b) = norm(a - b) / norm(b)
zmweight(U) = abs2(dot(zm, U)) / real(dot(zm, zm) * dot(U, U))      # on the macroscopic grid
tablename(n) = "kekule_zm_errors_$n"
for δ in δs
  n = round(Int, 1/δ)
  isfile(joinpath(DATADIR, tablename(n) * ".tsv")) && (println("δ = 1/$n: done, skipping"); continue)
  t0 = time()
  h = HoneycombTorus(g, δ)
  H = lattice_hamiltonian(m, h)
  U_ada0 = slaving(M, s0, zm, δ)
  d = fnorm(U_ada0 .- reconstruct_fields(ctx_ada, st_ada, 1, 0.0, δ, 2)) / fnorm(zm)
  d < 1e-10 || error("dressed datum mismatch: $d")
  ψ_pre = Kekule.micro_evolve(H, to_lattice(g, h, zm), Ts ./ δ)
  ψ_ada = Kekule.micro_evolve(H, to_lattice(g, h, U_ada0), Ts ./ δ)
  ws = resummed_states(M, s0, zm, Ts, δ)
  e = zeros(length(Ts), 7)
  for (k, T) in enumerate(Ts)
    for q in 1:3
      e[k, q] = relerr(to_lattice(g, h, reconstruct_fields(ctx_pre, st_pre, k, T, δ, q)), ψ_pre[k])
    end
    e[k, 4] = relerr(to_lattice(g, h, reconstruct_fields(ctx_ada, st_ada, k, T, δ, 2)), ψ_ada[k])
    e[k, 5] = relerr(to_lattice(g, h, resummed_field(M, s0, ws[k], T, δ)), ψ_ada[k])
    e[k, 6] = zmweight(from_lattice(g, h, ψ_pre[k]))
    e[k, 7] = zmweight(from_lattice(g, h, ψ_ada[k]))
  end
  @printf("δ = 1/%-3d %d sites, %.0f s\n", n, size(H, 1), time() - t0)
  for (k, T) in enumerate(Ts)
    T in (1.0, 3.0, 6.0, 9.0) && @printf("   T = %3.0f  c1p1 %.2e  c1p2 %.2e  c1p3 %.2e  c2 %.2e  c3 %.2e  zm weight %.6f %.6f\n", T, e[k, :]...)
  end
  save_table(tablename(n), ["T", "c1p1", "c1p2", "c1p3", "c2", "c3", "zm_weight_pre", "zm_weight_ada"], Ts, eachcol(e)...)
  if δ == δprof
    # radial profiles at the last time: Γ-sector amplitude, lattice vs predicted; zero mode
    U = from_lattice(g, h, ψ_ada[end])
    Ũ = resummed_field(M, s0, ws[end], Ts[end], δ)
    amp(u) = vec(sqrt.(sum(abs2, reshape(u, 6, :), dims=1)))
    Rr = vec(sqrt.(X1.^2 .+ X2.^2))
    edges = collect(0.0:0.25:8.0)
    ring(a) = [sqrt(sum(a[(Rr .≥ edges[i]) .& (Rr .< edges[i+1])].^2) / max(1, count((Rr .≥ edges[i]) .& (Rr .< edges[i+1])))) for i in 1:length(edges)-1]
    mid = (edges[1:end-1] .+ edges[2:end]) ./ 2
    save_table("kekule_zm_gamma_profile", ["R", "gamma_lattice", "gamma_predicted", "dirac_zero_mode"],
               mid, ring(amp(Pg(sΓ, U))), ring(amp(Pg(sΓ, Ũ))), ring(amp(zm)))
    @printf("   Γ profile at T = %g: max lattice %.3e, max predicted %.3e\n", Ts[end],
            maximum(ring(amp(Pg(sΓ, U)))), maximum(ring(amp(Pg(sΓ, Ũ)))))
  end
end
