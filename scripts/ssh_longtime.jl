# Range of validity at long times (Section SM5.3, Figure SM2): two coupled SSH chains with the barrier
# of ssh_barrier.jl (Section 4.2), the same data, and slow times up to T_max(δ) = c_T/δ²
# (t ~ δ⁻³), on a geometric time grid. Relative ℓ² errors on the lattice:
#   c1p1, c1p2  thm:main_higher_order, prescribed data, p = 1, 2   (vs the prescribed-data run)
#   c2          def:single, band-adapted data, p = 2               (vs the dressed-data run)
#   c3          reduced model H_{01} + δ𝒦^{(1)}_1 with (P + δS₁ + δ²S₂)w  (vs the dressed-data run)
#   rH          Theorem prop:rH, p = 2: (P+S)𝒢^{-1/2}e^{-iTℍ̃}𝒢^{1/2}φ₀
#               with ℍ̃ = ℍ₀ + δℍ₁ = H_{01} + δ𝒦^{(1)}_1 (no cutoff: 𝒦^{(1)}_1 = ββ*/2E is bounded)
#               (vs the dressed-data run: its datum (P+S)φ₀ is the dressed datum)
# plus ‖∂_X w‖/‖w‖ of the effective solution w(T) (uniform in T on a sector of class 𝓛₁).
# The macroscopic constructions are evaluated in closed form (src/LongTime.jl).
#
#   LT_KMAX=7 BANDRED_DATADIR=output/data_longtime julia --project=. -t auto scripts/ssh_longtime.jl
# Environment: LT_N (macro grid, default 511), LT_CT (default 0.25), LT_KMIN/LT_KMAX (δ = 2^-k;
# the paper uses LT_KMAX=7).

include(joinpath(@__DIR__, "..", "src", "BandReduction.jl"))
include(joinpath(@__DIR__, "..", "src", "CoupledSSH.jl"))
include(joinpath(@__DIR__, "..", "src", "Constructions.jl"))
include(joinpath(@__DIR__, "..", "src", "LongTime.jl"))
using .BandReduction, .CoupledSSH, .Constructions, .LongTime
using LinearAlgebra, Printf, FFTW
include(joinpath(@__DIR__, "..", "src", "DataIO.jl"))

L, N = 32.0, parse(Int, get(ENV, "LT_N", "511"))
m₀, V₀, β₀, w = 0.5, 2.0, 1.0, 2.0
ζ₀, σ, X₀ = 1.0, 2.0, -10.0
cT = parse(Float64, get(ENV, "LT_CT", "0.25"))
ks = parse(Int, get(ENV, "LT_KMIN", "3")):parse(Int, get(ENV, "LT_KMAX", "6"))
δs = 2.0 .^ (-ks)
Tmax(δ) = cT / δ^2
Tall = vcat(0.0, 2.0 .^ (-2:0.25:log2(Tmax(minimum(δs)))))

sech2(x) = sech(x)^2
p = SSHParams(α₁ = X -> 1.0, α₂ = X -> 1.0,
              M₁ = X -> m₀*σ3 + V₀*sech2(X/w)*σ0, M₂ = X -> -m₀*σ3,
              β  = X -> β₀*(1 + sech2(X/w))*σ0)
g = MacroGrid(L, N)
c = reduced_closures(p, g)
M = ReducedModel(c.H, c.P, c.ash, c.E)
n = 4N

# Data as in ssh_barrier.jl: upper branch of -vζσ₂ + m₀σ₃, mode by mode.
hs(k) = -p.v*k*σ2 + m₀*σ3
v₊ = eigen(Hermitian(hs(ζ₀))).vectors[:, 2]
ê = fft(exp.(-(g.X .- X₀).^2 ./ (2σ^2)) .* cis.(ζ₀ .* g.X))
C = zeros(ComplexF64, 4, N)
for j in 1:N
  Vp = eigen(Hermitian(hs(g.k[j]))).vectors[:, 2:2]
  C[1:2, j] = ê[j] .* (Vp * (Vp' * v₊))
end
φ₀ = vec(ifft(C, 2))
φ₀ ./= norm(φ₀) * sqrt(2L/N)

@time ctx_pre, st_pre = hierarchy_states_dense(M, φ₀, Tall)
@time ctx_ada, st_ada = hierarchy_states_dense(M, φ₀, Tall; adapted=true)
# check against the Krylov implementation at a few short times
Tchk = [0.0, 1.0, 4.0]
_, kr = hierarchy_states(M, φ₀, Tchk; p=2)
for (i, T) in enumerate(Tchk)
  k = findfirst(==(T), Tall)
  k === nothing && continue
  d = maximum(norm(st_pre[ℓ][k] - kr[ℓ][i]) / max(norm(kr[ℓ][i]), 1e-300) for ℓ in 1:2 if norm(kr[ℓ][i]) > 0)
  @printf("closed form vs Krylov hierarchy at T = %g: %.1e\n", T, d)
  d < 1e-8 || error("closed-form hierarchy disagrees with Krylov ($d)")
end

save_table("ssh_longtime_params", ["L", "N", "m0", "V0", "beta0", "w", "zeta0", "sigma", "X0", "E", "v", "cT"],
           [L], [N], [m₀], [V₀], [β₀], [w], [ζ₀], [σ], [X₀], [p.E], [p.v], [cT]; overwrite=true)

relerr(a, b) = norm(a - b) / norm(b)
idx1 = sector_indices(M, 1, n)
tablename(k) = "ssh_longtime_errors_$(2^k)"
for (δ, k) in zip(δs, ks)
  isfile(joinpath(DATADIR, tablename(k) * ".tsv")) && (println("δ = 2^-$k: done, skipping"); continue)
  t0 = time()
  kT = findall(T -> T ≤ Tmax(δ) * (1 + 1e-12), Tall)
  Ts = Tall[kT]
  H = lattice_hamiltonian(p, δ, L)
  U_ada0 = slaving(M, 1, φ₀, δ)
  d = norm(U_ada0 .- hierarchy_field(ctx_ada, st_ada, 1, 0.0, δ, 2)) / norm(φ₀)
  d < 1e-12 || error("dressed datum mismatch: $d")
  ψ_pre = evolve_long(H, to_lattice(g, φ₀, δ), Ts ./ δ)
  ψ_ada = evolve_long(H, to_lattice(g, U_ada0, δ), Ts ./ δ)
  Fℓ = EffectiveFlow(resummed_generator(M, 1, δ), n, idx1)
  w3 = flow(Fℓ, M.P(1, φ₀), Ts)
  wr = flow(Fℓ, lowdin_datum(M, 1, φ₀, δ), Ts)
  # rH and c3 coincide at T = 0 up to O(δ³) (both start from the dressed datum)
  @printf("  δ = 2^-%d: |rH(0) - dressed|/|φ₀| = %.1e\n", k, norm(lowdin_field(M, 1, wr[1], 0.0, δ) - U_ada0) / norm(φ₀))
  e = zeros(length(Ts), 6)
  for (i, T) in enumerate(Ts)
    kk = kT[i]
    e[i, 1] = relerr(to_lattice(g, hierarchy_field(ctx_pre, st_pre, kk, T, δ, 1), δ), ψ_pre[i])
    e[i, 2] = relerr(to_lattice(g, hierarchy_field(ctx_pre, st_pre, kk, T, δ, 2), δ), ψ_pre[i])
    e[i, 3] = relerr(to_lattice(g, hierarchy_field(ctx_ada, st_ada, kk, T, δ, 2), δ), ψ_ada[i])
    e[i, 4] = relerr(to_lattice(g, resummed_field(M, 1, w3[i], T, δ), δ), ψ_ada[i])
    e[i, 5] = relerr(to_lattice(g, lowdin_field(M, 1, wr[i], T, δ), δ), ψ_ada[i])
    e[i, 6] = h1_ratio(wr[i], 4, 1:2, L)
  end
  @printf("δ = 2^-%d  dim %6d  T ≤ %g  %.0f s\n", k, size(H, 1), Ts[end], time() - t0)
  for (i, T) in enumerate(Ts)
    (i == length(Ts) || T in (1.0, 4.0, 16.0, 64.0, 256.0, 1024.0)) &&
      @printf("   T = %7.2f  c1p1 %.2e  c1p2 %.2e  c2 %.2e  c3 %.2e  rH %.2e  |w|_H1/|w| %.3f\n", T, e[i, :]...)
  end
  save_table(tablename(k), ["T", "c1p1", "c1p2", "c2", "c3", "rH", "h1_w"], Ts, eachcol(e)...)
end
