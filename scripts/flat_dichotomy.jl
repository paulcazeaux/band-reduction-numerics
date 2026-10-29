# Flat vs dispersive sectors at long times (Section SM5.4, Figure SM3): the SSH chain coupled to a
# flat band of flat_band_conv.jl (Section 4.2), with two data, on the time scale T ≤ c_T/δ:
#   flat   φ₀ = (0, φ₀₀), Gaussian on the flat band      — sector 2 ∈ 𝓛₀ (b₀₂ = 0)
#   chain  Gaussian on the upper branch of the chain    — sector 1 ∈ 𝓛₁
# Effective Hamiltonians (Theorem prop:rH; Remark rem:rH_expansion):
#   first order   ℍ̃ = H_{0ℓ} + δℍ₁, ℍ₁ = Σ_ℓ (Σ₂ = -|γ|²/E, Σ₁ = γγ*/E);
#                 c3: (P+δS₁+δ²S₂)e^{-iTℍ̃}φ₀,  rH: (P+S)𝒢^{-1/2}e^{-iTℍ̃}𝒢^{1/2}φ₀  (dressed-data run)
#   second order  (flat datum only) ℍ₂ = P₂H₀a♯H₀a♯H₀P₂ = γ*H₀₁γ/E² (H₀₂ = 0, b₁ = 0, P₂b₂P₂ = 0);
#                 rH2: (P+δS₁+δ²S₂+δ³S₃)e^{-iT(δℍ₁+δ²ℍ₂)}φ₀ — the construction of prop:rH at p = 3: on the flat
#                 sector 𝒦^{(1)} = ℍ₁, 𝒦^{(2)} = ℍ₂, and 𝒢^{±1/2} = P ± ½δ²|γ|²/E² + O(δ³) commutes with ℍ₁, so
#                 𝒢^{-1/2}e^{-iTℍ̃}𝒢^{1/2} = e^{-iTℍ̃} up to O(δ⁴T) and the 𝒢 factors drop out;
#                 rH2_noH2: the same without ℍ₂ (not plotted)
#                 (both vs the run from the third-order dressed datum (P+δS₁+δ²S₂+δ³S₃)φ₀)
# Sobolev ratios ‖∂_X U‖/‖U‖ of the sector component of the lattice solution and of the effective
# solution: they grow like δT in the flat sector (momentum drift by -δ∇Σ₂) and stay bounded on 𝓛₁.
#
#   BANDRED_DATADIR=output/data_longtime julia --project=. -t auto scripts/flat_dichotomy.jl
# Environment: LT_N (default 511), LT_CT (default 8), LT_KMIN/LT_KMAX (δ = 2^-k).

include(joinpath(@__DIR__, "..", "src", "BandReduction.jl"))
include(joinpath(@__DIR__, "..", "src", "CoupledSSH.jl"))
include(joinpath(@__DIR__, "..", "src", "FlatBand.jl"))
include(joinpath(@__DIR__, "..", "src", "Constructions.jl"))
include(joinpath(@__DIR__, "..", "src", "LongTime.jl"))
using .BandReduction, .CoupledSSH, .FlatBand, .Constructions, .LongTime
using LinearAlgebra, Printf, FFTW
include(joinpath(@__DIR__, "..", "src", "DataIO.jl"))

L, N = 32.0, parse(Int, get(ENV, "LT_N", "511"))
m₀, γ₀, σ = 0.5, 0.6, 2.0
ζ₀, X₀ = 1.0, -10.0
cT = parse(Float64, get(ENV, "LT_CT", "8"))
ks = parse(Int, get(ENV, "LT_KMIN", "3")):parse(Int, get(ENV, "LT_KMAX", "7"))
δs = 2.0 .^ (-ks)
Tmax(δ) = cT / δ
Tall = vcat(0.0, 2.0 .^ (-2:0.25:log2(Tmax(minimum(δs)))))

sech2(x) = sech(x)^2
p = FlatParams(α₁ = X -> 1.0, M₁ = X -> m₀*σ3, γ = X -> γ₀*(1 + sech2(X/2)) * ComplexF64[1, 0.5im],
               φ₀₀ = X -> exp(-X^2/(2σ^2)))
g = MacroGrid(L, N)
c = flat_closures(p, g)
n = 3N
# b₂ (∝ ζ³, chain block only) is not implemented; it is only ever applied to flat-sector fields
# here (in 𝒦^{(2)}_2 and S₃ for ℓ = 2), on which it vanishes.
function H(i, u)
  i ≤ 1 && return c.H(i, u)
  i == 2 || error("b_$i not implemented")
  norm(c.P(1, u)) == 0 || error("b₂ applied to a field with chain components")
  return zero(u)
end
M = ReducedModel(H, c.P, c.ash, c.E)

φflat = ComplexF64.(reduce(vcat, [ComplexF64[0, 0, p.φ₀₀(X)] for X in g.X]))
φflat ./= norm(φflat) * sqrt(2L/N)
hs(k) = -p.v*k*σ2 + m₀*σ3
v₊ = eigen(Hermitian(hs(ζ₀))).vectors[:, 2]
ê = fft(exp.(-(g.X .- X₀).^2 ./ (2σ^2)) .* cis.(ζ₀ .* g.X))
Cc = zeros(ComplexF64, 3, N)
for j in 1:N
  Vp = eigen(Hermitian(hs(g.k[j]))).vectors[:, 2:2]
  Cc[1:2, j] = ê[j] .* (Vp * (Vp' * v₊))
end
φchain = vec(ifft(Cc, 2))
φchain ./= norm(φchain) * sqrt(2L/N)
seam = maximum(abs, reshape(φchain, 3, N)[:, [1, N]]) / maximum(abs, φchain)
seam < 1e-4 || error("chain data not small at the seam ($seam)")

# closed forms: ℍ₁ = Σ₂ = -|γ|²/E on the flat sector; ℍ₂ = γ*H₀₁γ/E²
let u = φflat, γx = p.γ.(g.X)
  Σu = -abs2.(norm.(γx)) ./ p.E .* reshape(u, 3, N)[3, :]
  d1 = norm(reshape(K1(M, 2, u), 3, N)[3, :] - Σu) / norm(Σu)
  γu = reduce(hcat, [γx[j] .* reshape(u, 3, N)[3, j] for j in 1:N])
  H01γu = reshape(c.H(0, vec(vcat(γu, zeros(1, N)))), 3, N)[1:2, :]
  ref = [dot(γx[j], H01γu[:, j]) for j in 1:N] ./ p.E^2
  d2 = norm(reshape(K2(M, 2, u), 3, N)[3, :] - ref) / norm(ref)
  @printf("closed forms: |ℍ₁ - Σ₂| %.1e, |𝒦^(2)_2 - γ*H₀₁γ/E²| %.1e (relative)\n", d1, d2)
  max(d1, d2) < 1e-12 || error("closed forms do not match")
end

save_table("flat_dichotomy_params", ["L", "N", "m0", "gamma0", "sigma", "zeta0", "X0", "E", "v", "cT"],
           [L], [N], [m₀], [γ₀], [σ], [ζ₀], [X₀], [p.E], [p.v], [cT]; overwrite=true)

relerr(a, b) = norm(a - b) / norm(b)
for (δ, k) in zip(δs, ks)
  kT = findall(T -> T ≤ Tmax(δ) * (1 + 1e-12), Tall)
  Ts = Tall[kT]
  Hlat = nothing
  for (name, φ₀, ℓ, rows) in (("flat", φflat, 2, 3:3), ("chain", φchain, 1, 1:2))
    tab = "flat_dichotomy_$(name)_$(2^k)"
    isfile(joinpath(DATADIR, tab * ".tsv")) && (println("$name, δ = 2^-$k: done, skipping"); continue)
    t0 = time()
    Hlat === nothing && (Hlat = lattice_hamiltonian(p, δ, L))
    idx = sector_indices(M, ℓ, n)
    d2 = slaving(M, ℓ, φ₀, δ)
    ψ2 = evolve_long(Hlat, to_lattice(g, d2, δ), Ts ./ δ)
    F1 = EffectiveFlow(resummed_generator(M, ℓ, δ), n, idx)
    w3 = flow(F1, M.P(ℓ, φ₀), Ts)
    wr = flow(F1, lowdin_datum(M, ℓ, φ₀, δ), Ts)
    cols = Dict{String,Vector{Float64}}()
    cols["c3"] = [relerr(to_lattice(g, resummed_field(M, ℓ, w3[i], T, δ), δ), ψ2[i]) for (i, T) in enumerate(Ts)]
    cols["rH"] = [relerr(to_lattice(g, lowdin_field(M, ℓ, wr[i], T, δ), δ), ψ2[i]) for (i, T) in enumerate(Ts)]
    cols["h1_lattice"] = [h1_ratio(ψ, 3, rows, L) for ψ in ψ2]
    cols["h1_w"] = [h1_ratio(w, 3, rows, L) for w in wr]
    head = ["T", "c3", "rH", "h1_lattice", "h1_w"]
    if name == "flat"
      d3 = slaving3(M, ℓ, φ₀, δ)
      ψ3 = evolve_long(Hlat, to_lattice(g, d3, δ), Ts ./ δ)
      F2 = EffectiveFlow(u -> K0(M, ℓ, u) .+ δ .* K1(M, ℓ, u) .+ δ^2 .* K2(M, ℓ, u), n, idx)
      w2 = flow(F2, M.P(ℓ, φ₀), Ts)
      w2n = flow(F1, M.P(ℓ, φ₀), Ts)
      field3(w, T) = cis(-M.E[ℓ]*T/δ) .* slaving3(M, ℓ, w, δ)
      cols["rH2"] = [relerr(to_lattice(g, field3(w2[i], T), δ), ψ3[i]) for (i, T) in enumerate(Ts)]
      cols["rH2_noH2"] = [relerr(to_lattice(g, field3(w2n[i], T), δ), ψ3[i]) for (i, T) in enumerate(Ts)]
      cols["h1_w2"] = [h1_ratio(w, 3, rows, L) for w in w2]
      append!(head, ["rH2", "rH2_noH2", "h1_w2"])
    end
    @printf("%-5s δ = 2^-%d  dim %6d  T ≤ %g  %.0f s\n", name, k, size(Hlat, 1), Ts[end], time() - t0)
    for (i, T) in enumerate(Ts)
      (i == length(Ts) || T in (1.0, 4.0, 16.0, 64.0, 256.0)) &&
        println("   T = ", rpad(T, 7), join(["$h $(@sprintf("%.2e", cols[h][i]))" for h in head[2:end]], "  "))
    end
    save_table(tab, head, Ts, (cols[h] for h in head[2:end])...)
  end
end
