# SSH chain coupled to a flat band (Section 4.2, Figure 1; derivation in SM2.2), data on the
# flat band. Chain: α₁ = 1, M₁ = m₀σ₃; coupling γ(X) = γ₀(1 + sech²(X/2))(1, i/2); E = 1, v = 2.
# Relative ℓ² errors on the lattice at every T:
#   c1p1, c1p2  thm:main_higher_order, prescribed data, p = 1, 2 (vs the prescribed-data run)
#   c2          def:single, band-adapted datum (−δγφ₀₀/E, φ₀₀) + O(δ²), p = 2
#   c3          reduced model δΣ₂ = −δ|γ|²/E on the flat sector, with the slaving map
# The flat sector has 𝐇₀₂ = 0, so its whole dynamics at this order is the phase e^{iδT|γ|²/E}:
# expanded (secular, growing like δT) in C1/C2, exponentiated in C3.
# Emission (mechanism M2): chain amplitude at T_em, prescribed vs dressed runs vs the predicted
# packet δφ_in^{1,1} = δE⁻¹e^{−iT𝐇₀₁}[γφ₀₀] (up to sign), at δ = δem.
#
#   BANDRED_DATADIR=output/data_conv julia --project=. -t auto scripts/flat_band_conv.jl

include(joinpath(@__DIR__, "..", "src", "BandReduction.jl"))
include(joinpath(@__DIR__, "..", "src", "CoupledSSH.jl"))
include(joinpath(@__DIR__, "..", "src", "FlatBand.jl"))
include(joinpath(@__DIR__, "..", "src", "Constructions.jl"))
using .BandReduction, .CoupledSSH, .FlatBand, .Constructions
using LinearAlgebra, Printf
include(joinpath(@__DIR__, "..", "src", "DataIO.jl"))

L, N = 32.0, 1023
m₀, γ₀, σ = 0.5, parse(Float64, get(ENV, "FLAT_GAMMA0", "0.6")), 2.0
Ts = collect(0.0:0.5:24.0)
δs = 2.0 .^ (-3:-1:-7)
Tem, δem = 6.0, 1/64

sech2(x) = sech(x)^2
p = FlatParams(α₁ = X -> 1.0, M₁ = X -> m₀*σ3, γ = X -> γ₀*(1 + sech2(X/2)) * ComplexF64[1, 0.5im],
               φ₀₀ = X -> exp(-X^2/(2σ^2)))
g = MacroGrid(L, N)
c = flat_closures(p, g)
M = ReducedModel(c.H, c.P, c.ash, c.E)
φ₀ = ComplexF64.(reduce(vcat, [ComplexF64[0, 0, p.φ₀₀(X)] for X in g.X]))
φ₀ ./= norm(φ₀) * sqrt(2L/N)
Σmin, Σmax = extrema(-abs2.(norm.(p.γ.(g.X))) ./ p.E)
@printf("flat-band self-energy Σ₂ = -|γ|²/E ∈ [%.3f, %.3f]\n", Σmin, Σmax)

@time ctx_pre, st_pre = hierarchy_states(M, φ₀, Ts; p=2)
@time ctx_ada, st_ada = hierarchy_states(M, φ₀, Ts; p=2, adapted=true)

save_table("flat_conv_params", ["L", "N", "m0", "gamma0", "sigma", "E", "v", "Tem", "delta_em"],
           [L], [N], [m₀], [γ₀], [σ], [p.E], [p.v], [Tem], [δem]; overwrite=true)

relerr(a, b) = norm(a - b) / norm(b)
chainamp(ψ) = (Ψ = reshape(ψ, 3, :); vec(sqrt.(abs2.(Ψ[1, :]) .+ abs2.(Ψ[2, :]))))
tablename(n) = "flat_conv_errors_$n"
for δ in δs
  n = round(Int, 1/δ)
  isfile(joinpath(DATADIR, tablename(n) * ".tsv")) && (println("δ = 1/$n: done, skipping"); continue)
  t0 = time()
  H = lattice_hamiltonian(p, δ, L)
  U_ada0 = slaving(M, 2, φ₀, δ)
  d = norm(U_ada0 .- hierarchy_field(ctx_ada, st_ada, 1, 0.0, δ, 2)) / norm(φ₀)
  d < 1e-12 || error("dressed datum mismatch: $d")
  ψ_pre = evolve_micro(H, to_lattice(g, φ₀, δ), Ts ./ δ)
  ψ_ada = evolve_micro(H, to_lattice(g, U_ada0, δ), Ts ./ δ)
  ws = resummed_states(M, 2, φ₀, Ts, δ)
  e = zeros(length(Ts), 4)
  for (k, T) in enumerate(Ts)
    e[k, 1] = relerr(to_lattice(g, hierarchy_field(ctx_pre, st_pre, k, T, δ, 1), δ), ψ_pre[k])
    e[k, 2] = relerr(to_lattice(g, hierarchy_field(ctx_pre, st_pre, k, T, δ, 2), δ), ψ_pre[k])
    e[k, 3] = relerr(to_lattice(g, hierarchy_field(ctx_ada, st_ada, k, T, δ, 2), δ), ψ_ada[k])
    e[k, 4] = relerr(to_lattice(g, resummed_field(M, 2, ws[k], T, δ), δ), ψ_ada[k])
  end
  @printf("δ = 1/%-3d %.0f s\n", n, time() - t0)
  for (k, T) in enumerate(Ts)
    T in (1.0, 6.0, 12.0, 24.0) && @printf("   T = %4.1f  c1p1 %.2e  c1p2 %.2e  c2 %.2e  c3 %.2e\n", T, e[k, :]...)
  end
  save_table(tablename(n), ["T", "c1p1", "c1p2", "c2", "c3"], Ts, eachcol(e)...)
  if δ == δem
    k = findfirst(==(Tem), Ts)
    xs = δ .* lattice_sites(δ, L)
    emitted = Vector(Constructions.comp(ctx_pre[1], st_pre[1][k], 1))          # φ_in^{1,1}(T_em), chain sector
    pred = δ .* chainamp(cis(-p.E*Tem/δ) .* emitted) # amplitude, macro grid
    save_table("flat_emission_lattice", ["X", "prescribed", "dressed"], xs,
               chainamp(ψ_pre[k]) ./ sqrt(δ), chainamp(ψ_ada[k]) ./ sqrt(δ))
    save_table("flat_emission_predicted", ["X", "predicted"], g.X, pred)
    @printf("   emission at T = %g: max chain amplitude prescribed %.3e, dressed %.3e, predicted %.3e\n", Tem,
            maximum(chainamp(ψ_pre[k]) ./ sqrt(δ)), maximum(chainamp(ψ_ada[k]) ./ sqrt(δ)), maximum(pred))
  end
end
