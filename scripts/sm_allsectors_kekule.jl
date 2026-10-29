# Prescribed data seen as data in all sectors (Remark rem:all_sectors; Section SM5.6, Figure SM5):
# Kekulé vortex scattering, setup A2 (kekule_scatter_setup.jl, environment in run_all.sh), datum φ₀ on the upper branch of the Dirac sector. With
# u = (I + Σ_ℓ S^ℓ)⁻¹φ₀ (Neumann series, p = 3), each sector — the Dirac sector and the Γ-point
# sectors E_± (class 𝓛₀, ℍ^± = ∓δOp^w(¾|ζ|²) + O(δ²)) — is evolved by its own ℍ̃^ℓ (p = 3) from
# 𝒢^{1/2}P_ℓu, and Ũ(T) = Σ_ℓ e^{-iE_ℓT/δ}(P_ℓ + S^ℓ)𝒢_ℓ^{-1/2}w_ℓ(T). Per-group relative errors
# (sectors from from_lattice) against the lattice run from φ₀, at the times of kekule_scatter.jl
# (whose errors for the plain construction p = 3 are in output/data_kekule_A2:
# kekule_scatter_errors_plain_n): dirac, gamma, lattice_total, gamma norms;
# plus, at δ = 1/32, Γ-sector amplitude snapshots (lattice and all-sector construction).
#
#   KEK_*=... BANDRED_DATADIR=output/data_sm julia --project=. -t auto scripts/sm_allsectors_kekule.jl  (see run_all.sh)

include(joinpath(@__DIR__, "kekule_scatter_setup.jl"))
include(joinpath(@__DIR__, "..", "src", "Constructions.jl"))
using .Constructions

Ts = collect(0.0:1.0:envf("KEK_TMAX", 9.0))
Tsnap = [0.0, 3.0, 6.0, 9.0]
δs = [1/16, 1/32, 1/64]
δsnap = 1/32
pord = 3
foreach(δ -> HoneycombTorus(g, δ), δs)

s0 = findfirst(E -> abs(E) < 1e-8, m.E)
sΓ = [ℓ for ℓ in eachindex(m.E) if ℓ != s0]
groups = [("dirac", [s0]), ("gamma", sΓ)]
ashs = [Kekule.ash(m, ℓ) for ℓ in eachindex(m.E)]
M = ReducedModel((i, u) -> Kekule.apply_b(m, g, i, u), (ℓ, u) -> Kekule.pointwise(m.P[ℓ], u),
                 (ℓ, u) -> Kekule.pointwise(ashs[ℓ], u), m.E)
Pg(ls, u) = sum(Kekule.pointwise(m.P[ℓ], u) for ℓ in ls)
fnorm(u) = Kekule.field_norm(g, u)
amp(u) = reshape(vec(sqrt.(sum(abs2, reshape(u, 6, :), dims=1))), N)
relerr(a, b) = (nb = fnorm(b); nb < 1e-14 ? NaN : fnorm(a) / nb)

for δ in δs
  n = round(Int, 1/δ)
  tab = "sm_allsectors_kekule_$n"
  isfile(joinpath(DATADIR, tab * ".tsv")) && (println("δ = 1/$n: done, skipping"); continue)
  t0 = time()
  h = HoneycombTorus(g, δ)
  H = lattice_hamiltonian(m, h)
  u = allsector_datum(M, φ₀, δ; p=pord)
  back = sum(M.P(ℓ, u) .+ Sop(M, ℓ, u, δ, pord) for ℓ in eachindex(m.E))
  @printf("δ = 1/%d: Neumann datum, |Σ(P+S)u − φ₀|/|φ₀| = %.1e; seed norms %s\n", n, fnorm(back .- φ₀) / fnorm(φ₀),
          join([@sprintf("%+.1f: %.1e", m.E[ℓ], fnorm(M.P(ℓ, u))) for ℓ in eachindex(m.E)], ", "))
  ws = [hermitian_flow(rH_generator(M, ℓ, δ; p=pord), rH_datum(M, ℓ, u, δ; p=pord), Ts) for ℓ in eachindex(m.E)]
  Ũ = [sum(rH_field(M, ℓ, ws[ℓ][k], T, δ; p=pord) for ℓ in eachindex(m.E)) for (k, T) in enumerate(Ts)]
  ψ = Kekule.micro_evolve(H, to_lattice(g, h, φ₀), Ts ./ δ)
  Us = [from_lattice(g, h, x) for x in ψ]
  cols, header = Any[Ts], ["T"]
  for (gname, ls) in groups
    e = [relerr(Pg(ls, Us[k] .- Ũ[k]), Pg(ls, Us[k])) for k in eachindex(Ts)]
    push!(cols, e); push!(header, gname)
    @printf("   %-6s rel. error: %s\n", gname, join((@sprintf("%.2e", x) for x in e), " "))
  end
  push!(cols, [norm(to_lattice(g, h, Ũ[k]) - ψ[k]) / norm(ψ[k]) for k in eachindex(Ts)]); push!(header, "lattice_total")
  push!(cols, [fnorm(Pg(sΓ, Us[k])) for k in eachindex(Ts)]); push!(header, "gamma_norm_micro")
  push!(cols, [fnorm(Pg(sΓ, Ũ[k])) for k in eachindex(Ts)]); push!(header, "gamma_norm_reduced")
  @printf("δ = 1/%-3d %d sites, %.0f s\n", n, size(H, 1), time() - t0)
  save_table(tab, header, cols...)
  if δ == δsnap
    for T in Tsnap
      k = findfirst(==(T), Ts)
      save_matrix(@sprintf("sm_allsectors_kekule_T%02d_gamma_full", round(Int, T)), amp(Pg(sΓ, Us[k])))
      save_matrix(@sprintf("sm_allsectors_kekule_T%02d_gamma_reduced", round(Int, T)), amp(Pg(sΓ, Ũ[k])))
    end
    save_table("sm_allsectors_kekule_x1", ["X1"], g.x[1]; overwrite=true)
    save_table("sm_allsectors_kekule_x2", ["X2"], g.x[2]; overwrite=true)
  end
end
