# Rates up to p = 3 (Section SM5.2, Figure SM1; Theorem thm:main_higher_order, Definition
# def:single, Theorem prop:rH with Remark rem:rH_expansion), for the two chain models of §4.2:
#   ssh   two coupled SSH chains with the barrier of ssh_barrier.jl, datum on the upper branch of chain 1
#   flat  SSH chain coupled to a flat band (flat_band_conv.jl), Gaussian datum on the flat band
# Relative ℓ² errors on the lattice at every T of Ts:
#   c1p2        prescribed data, p = 2                          (vs the run from φ₀)
#   c2          band-adapted data, p = 2                        (vs the run from Π^δφ₀ at order 2)
# (both in closed form, LongTime.hierarchy_states_dense; the expansions with p = 3 are not computed:
# their Krylov stepping is very slow, the generator being non-normal with the large b₂ couplings)
#   rH2, rH3    Theorem prop:rH with ℍ̃ = ℍ₀ + δℍ₁ (p = 2) and ℍ₀ + δℍ₁ + δ²ℍ₂ (p = 3), S to order p,
#               𝒢^{±1/2} expanded to order δ^p (Constructions.rH_*)  (vs the same dressed-data runs)
#   flat only: rH3_noterm, as rH3 without the term P𝐇₀a♯𝐇₀a♯𝐇₀P of ℍ₂
# b₂ = (v³/24)αζ³σ₂ (CoupledSSH/FlatBand) enters the order-3 constructions; the lattice contains it.
#
#   BANDRED_DATADIR=output/data_sm julia --project=. -t auto scripts/sm_rates_chains.jl

include(joinpath(@__DIR__, "..", "src", "BandReduction.jl"))
include(joinpath(@__DIR__, "..", "src", "CoupledSSH.jl"))
include(joinpath(@__DIR__, "..", "src", "FlatBand.jl"))
include(joinpath(@__DIR__, "..", "src", "Constructions.jl"))
include(joinpath(@__DIR__, "..", "src", "LongTime.jl"))
using .BandReduction, .CoupledSSH, .FlatBand, .Constructions, .LongTime
using LinearAlgebra, Printf, FFTW
include(joinpath(@__DIR__, "..", "src", "DataIO.jl"))

L, N = 32.0, 1023
m₀, V₀, β₀, w = 0.5, 2.0, 1.0, 2.0
ζ₀, σ, X₀ = 1.0, 2.0, -10.0
γ₀ = 0.6
Ts = collect(0.0:0.5:24.0)
δs = 2.0 .^ (-3:-1:-7)
g = MacroGrid(L, N)
sech2(x) = sech(x)^2
relerr(a, b) = norm(a - b) / norm(b)

# SSH barrier: parameters and data of ssh_barrier.jl
pS = SSHParams(α₁ = X -> 1.0, α₂ = X -> 1.0,
               M₁ = X -> m₀*σ3 + V₀*sech2(X/w)*σ0, M₂ = X -> -m₀*σ3,
               β  = X -> β₀*(1 + sech2(X/w))*σ0)
cS = reduced_closures(pS, g)
MS = ReducedModel(cS.H, cS.P, cS.ash, cS.E)
hs(k) = -pS.v*k*σ2 + m₀*σ3
v₊ = eigen(Hermitian(hs(ζ₀))).vectors[:, 2]
ê = fft(exp.(-(g.X .- X₀).^2 ./ (2σ^2)) .* cis.(ζ₀ .* g.X))
C = zeros(ComplexF64, 4, N)
for j in 1:N
  Vp = eigen(Hermitian(hs(g.k[j]))).vectors[:, 2:2]
  C[1:2, j] = ê[j] .* (Vp * (Vp' * v₊))
end
φS = vec(ifft(C, 2)); φS ./= norm(φS) * sqrt(2L/N)

# Flat band: parameters and data of flat_band_conv.jl / flat_dichotomy.jl
pF = FlatParams(α₁ = X -> 1.0, M₁ = X -> m₀*σ3, γ = X -> γ₀*(1 + sech2(X/2)) * ComplexF64[1, 0.5im],
                φ₀₀ = X -> exp(-X^2/(2σ^2)))
cF = flat_closures(pF, g)
MF = ReducedModel(cF.H, cF.P, cF.ash, cF.E)
φF = ComplexF64.(reduce(vcat, [ComplexF64[0, 0, pF.φ₀₀(X)] for X in g.X])); φF ./= norm(φF) * sqrt(2L/N)

"ℍ₂ without the term P𝐇₀a♯𝐇₀a♯𝐇₀P."
rH2_noterm(M, ℓ, u) = (v = M.P(ℓ, u); rH2(M, ℓ, v) .- M.P(ℓ, M.H(0, M.ash(ℓ, M.H(0, M.ash(ℓ, M.H(0, v)))))))

save_table("sm_rates_chains_params", ["L", "N", "m0", "V0", "beta0", "w", "zeta0", "sigma", "X0", "gamma0", "E", "v"],
           [L], [N], [m₀], [V₀], [β₀], [w], [ζ₀], [σ], [X₀], [γ₀], [pS.E], [pS.v]; overwrite=true)

for (name, p, M, φ₀, ℓ, ncomp) in (("ssh", pS, MS, φS, 1, 4), ("flat", pF, MF, φF, 2, 3))
  n = ncomp * N
  @time ctx_pre, st_pre = hierarchy_states_dense(M, φ₀, Ts)
  @time ctx_ada, st_ada = hierarchy_states_dense(M, φ₀, Ts; adapted=true)
  ctx3, st3 = hierarchy_states(M, φ₀, [0.0]; p=3, adapted=true)      # order-3 dressed datum at T = 0
  flush(stdout)
  idx = sector_indices(M, ℓ, n)
  for δ in δs
    k = round(Int, 1/δ)
    tab = "sm_rates_$(name)_$k"
    isfile(joinpath(DATADIR, tab * ".tsv")) && (println("$name, δ = 1/$k: done, skipping"); continue)
    t0 = time()
    H = lattice_hamiltonian(p, δ, L)
    d2, d3 = slaving(M, ℓ, φ₀, δ), slaving3(M, ℓ, φ₀, δ)
    max(norm(d2 - hierarchy_field(ctx_ada, st_ada, 1, 0.0, δ, 2)), norm(d3 - hierarchy_field(ctx3, st3, 1, 0.0, δ, 3))) <
      1e-12 * norm(φ₀) || error("dressed data mismatch (lem:Pi_S)")
    ψ_pre = evolve_micro(H, to_lattice(g, φ₀, δ), Ts ./ δ)
    ψ_2 = evolve_micro(H, to_lattice(g, d2, δ), Ts ./ δ)
    ψ_3 = evolve_micro(H, to_lattice(g, d3, δ), Ts ./ δ)
    F2 = EffectiveFlow(rH_generator(M, ℓ, δ; p=2), n, idx)
    F3 = EffectiveFlow(rH_generator(M, ℓ, δ; p=3), n, idx)
    w2 = flow(F2, rH_datum(M, ℓ, φ₀, δ; p=2), Ts)
    w3 = flow(F3, rH_datum(M, ℓ, φ₀, δ; p=3), Ts)
    cols = Dict{String,Vector{Float64}}()
    lat(U) = to_lattice(g, U, δ)
    cols["c1p2"] = [relerr(lat(hierarchy_field(ctx_pre, st_pre, i, T, δ, 2)), ψ_pre[i]) for (i, T) in enumerate(Ts)]
    cols["c2"] = [relerr(lat(hierarchy_field(ctx_ada, st_ada, i, T, δ, 2)), ψ_2[i]) for (i, T) in enumerate(Ts)]
    cols["rH2"] = [relerr(lat(rH_field(M, ℓ, w2[i], T, δ; p=2)), ψ_2[i]) for (i, T) in enumerate(Ts)]
    cols["rH3"] = [relerr(lat(rH_field(M, ℓ, w3[i], T, δ; p=3)), ψ_3[i]) for (i, T) in enumerate(Ts)]
    head = ["T", "c1p2", "c2", "rH2", "rH3"]
    if name == "flat"
      gen_nt = u -> (v = M.P(ℓ, u); K0(M, ℓ, v) .+ δ .* K1(M, ℓ, v) .+ δ^2 .* rH2_noterm(M, ℓ, v))
      wn = flow(EffectiveFlow(gen_nt, n, idx), rH_datum(M, ℓ, φ₀, δ; p=3), Ts)
      cols["rH3_noterm"] = [relerr(lat(rH_field(M, ℓ, wn[i], T, δ; p=3)), ψ_3[i]) for (i, T) in enumerate(Ts)]
      push!(head, "rH3_noterm")
    end
    @printf("%-4s δ = 1/%-3d dim %6d  %.0f s\n", name, k, size(H, 1), time() - t0)
    for (i, T) in enumerate(Ts)
      T in (4.0, 12.0, 24.0) && println("   T = ", rpad(T, 5), join(["$h $(@sprintf("%.2e", cols[h][i]))" for h in head[2:end]], "  "))
    end
    save_table(tab, head, Ts, (cols[h] for h in head[2:end])...)
    flush(stdout)
  end
end
