# Two coupled SSH chains (Section 4.2, Figure 1): a massive Dirac packet in chain 1 crosses a smooth
# barrier, the chains being coupled everywhere and twice as strongly in the barrier region:
#   α₁ = α₂ = 1,  M₁(X) = m₀σ₃ + V₀ sech²(X/w)σ₀,  M₂ = -m₀σ₃,  β(X) = β₀(1 + sech²(X/w)) I₂.
# Data: Gaussian on the upper branch of the free chain-1 Dirac symbol -vζσ₂ + m₀σ₃ at ζ₀.
# Errors (relative ℓ² on the lattice) of the three constructions at every T:
#   c1p1, c1p2  thm:main_higher_order, prescribed data, p = 1, 2   (vs the prescribed-data run)
#   c2          def:single, band-adapted data, p = 2               (vs the dressed-data run)
#   c3          resummed H_{01} + δ𝒦^{(1)}_1 with the slaving map  (vs the dressed-data run)
# The dressed datum is (P₁ + δS₁ + δ²S₂)φ₀ = Π^δφ₀, shared by c2 and c3.
#
#   BANDRED_DATADIR=output/data_conv julia --project=. -t auto scripts/ssh_barrier.jl

include(joinpath(@__DIR__, "..", "src", "BandReduction.jl"))
include(joinpath(@__DIR__, "..", "src", "CoupledSSH.jl"))
include(joinpath(@__DIR__, "..", "src", "Constructions.jl"))
using .BandReduction, .CoupledSSH, .Constructions
using LinearAlgebra, Printf, FFTW
include(joinpath(@__DIR__, "..", "src", "DataIO.jl"))

L, N = 32.0, 1023
m₀, V₀, β₀, w = 0.5, 2.0, 1.0, 2.0
ζ₀, σ, X₀ = 1.0, 2.0, -10.0
Ts = collect(0.0:0.5:24.0)
δs = 2.0 .^ (-3:-1:-7)

sech2(x) = sech(x)^2
p = SSHParams(α₁ = X -> 1.0, α₂ = X -> 1.0,
              M₁ = X -> m₀*σ3 + V₀*sech2(X/w)*σ0, M₂ = X -> -m₀*σ3,
              β  = X -> β₀*(1 + sech2(X/w))*σ0)
g = MacroGrid(L, N)
c = reduced_closures(p, g)
M = ReducedModel(c.H, c.P, c.ash, c.E)

# Data on the upper branch of -vζσ₂ + m₀σ₃ (chain 1, far from the barrier), mode by mode:
# the envelope times the projection of the upper eigenvector at ζ₀ (consistent phases).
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
# φ₀ is built spectrally, hence periodic and band-limited (no Gibbs tail as in Kekulé setup A);
# the branch projection has an exponential tail ~ e^{-m₀|X|/v}, small but not zero at the seam.
seam = maximum(abs, reshape(φ₀, 4, N)[:, [1, N]]) / maximum(abs, φ₀)
seam < 1e-4 || error("data not small at the seam ($seam)")
@printf("relative size of the data at the seam: %.1e\n", seam)
Ep = sqrt(m₀^2 + (p.v*ζ₀)^2)
@printf("packet energy %.3f, group velocity %.3f, barrier height %.2f, ‖β‖ ∈ [%.2f, %.2f]\n",
        Ep, p.v^2*ζ₀/Ep, V₀, β₀, 2β₀)

@time ctx_pre, st_pre = hierarchy_states(M, φ₀, Ts; p=2)
@time ctx_ada, st_ada = hierarchy_states(M, φ₀, Ts; p=2, adapted=true)

save_table("ssh_barrier_params", ["L", "N", "m0", "V0", "beta0", "w", "zeta0", "sigma", "X0", "E", "v"],
           [L], [N], [m₀], [V₀], [β₀], [w], [ζ₀], [σ], [X₀], [p.E], [p.v]; overwrite=true)

relerr(a, b) = norm(a - b) / norm(b)
chain(ψ, rows) = (Ψ = reshape(ψ, 4, :); norm(Ψ[rows, :])^2)
tablename(n) = "ssh_barrier_errors_$n"
for δ in δs
  n = round(Int, 1/δ)
  isfile(joinpath(DATADIR, tablename(n) * ".tsv")) && (println("δ = 1/$n: done, skipping"); continue)
  t0 = time()
  H = lattice_hamiltonian(p, δ, L)
  U_ada0 = slaving(M, 1, φ₀, δ)
  d = norm(U_ada0 .- hierarchy_field(ctx_ada, st_ada, 1, 0.0, δ, 2)) / norm(φ₀)
  d < 1e-12 || error("dressed datum mismatch: $d")
  ψ_pre = evolve_micro(H, to_lattice(g, φ₀, δ), Ts ./ δ)
  ψ_ada = evolve_micro(H, to_lattice(g, U_ada0, δ), Ts ./ δ)
  ws = resummed_states(M, 1, φ₀, Ts, δ)
  e = zeros(length(Ts), 4)
  for (k, T) in enumerate(Ts)
    e[k, 1] = relerr(to_lattice(g, hierarchy_field(ctx_pre, st_pre, k, T, δ, 1), δ), ψ_pre[k])
    e[k, 2] = relerr(to_lattice(g, hierarchy_field(ctx_pre, st_pre, k, T, δ, 2), δ), ψ_pre[k])
    e[k, 3] = relerr(to_lattice(g, hierarchy_field(ctx_ada, st_ada, k, T, δ, 2), δ), ψ_ada[k])
    e[k, 4] = relerr(to_lattice(g, resummed_field(M, 1, ws[k], T, δ), δ), ψ_ada[k])
  end
  # chain-2 weight (emission, mechanism M2) at the end, prescribed vs dressed data
  em_pre, em_ada = chain(ψ_pre[end], 3:4) / norm(ψ_pre[end])^2, chain(ψ_ada[end], 3:4) / norm(ψ_ada[end])^2
  @printf("δ = 1/%-3d dim %6d  %.0f s;  chain-2 weight at T=%g: prescribed %.2e, dressed %.2e\n",
          n, size(H, 1), time() - t0, Ts[end], em_pre, em_ada)
  for (k, T) in enumerate(Ts)
    T in (1.0, 6.0, 12.0, 24.0) && @printf("   T = %4.1f  c1p1 %.2e  c1p2 %.2e  c2 %.2e  c3 %.2e\n", T, e[k, :]...)
  end
  save_table(tablename(n), ["T", "c1p1", "c1p2", "c2", "c3", "chain2_pre", "chain2_ada"], Ts, eachcol(e)...,
             [chain(ψ, 3:4) / norm(ψ)^2 for ψ in ψ_pre], [chain(ψ, 3:4) / norm(ψ)^2 for ψ in ψ_ada])
end
