# Kekulé-O graphene: a Dirac packet scattering off a Kekulé vortex (Section 4.3, Figure 2: snapshots;
# Section SM5.6, Figure SM5: errors of the plain construction with p = 3).
# Predictions: (1) the Dirac packet scatters off the vortex (leading order H_{0,0});
# (2) the Γ-point seeds ±⅓Op^w(Γ_±)φ₀ (eq:seed) are left at the launch site; (3) no new Γ
# emission at the vortex — the Γ content moving with the packet is the slaved admixture
# δ²φ_out^{2,0}; (4) with band-adapted data the imprint is absent.
# The lattice solution is split into sectors exactly with from_lattice (Fourier windows around
# nG), and compared with the p = 3 reduced model, plain and with resummed seeds (resum_seeds).
# Per-δ results are checkpointed; existing data files are never overwritten (DataIO).
#
#   KEK_*=... BANDRED_DATADIR=output/data_kekule_A2 julia --project=. -t auto scripts/kekule_scatter.jl  (see run_all.sh)

include(joinpath(@__DIR__, "kekule_scatter_setup.jl"))

Ts = collect(0.0:1.0:envf("KEK_TMAX", 8.0))
Tsnap = parse.(Float64, split(get(ENV, "KEK_TSNAP", "0,2,4,6,8"), ","))
tag = get(ENV, "KEK_TAG", "")
δs = [1/16, 1/32, 1/64]
δsnap = 1/32

foreach(δ -> HoneycombTorus(g, δ), δs)       # fail fast if the torus is not commensurate for some δ

s0 = findfirst(E -> abs(E) < 1e-8, m.E)
sΓ = [ℓ for ℓ in eachindex(m.E) if ℓ != s0]
groups = [("dirac", [s0]), ("gamma", sΓ)]
Pg(ls, u) = sum(Kekule.pointwise(m.P[ℓ], u) for ℓ in ls)
amp(u) = reshape(vec(sqrt.(sum(abs2, reshape(u, 6, :), dims=1))), N)
relerr(a, b) = (nb = Kekule.field_norm(g, b); nb < 1e-14 ? NaN : Kekule.field_norm(g, a) / nb)
E3 = sqrt(9/4*sum(abs2, ζ₀) + 9abs2(p.Δ(X0...)))
@printf("|Δ(X₀)| = %.3f, energy of the packet ≈ %.3f, group speed ≈ %.3f\n", abs(p.Δ(X0...)), E3, 9/4*norm(ζ₀)/E3)

@time ctx_pre, st_pre = sector_states(m, g, φ₀, Ts)
@time ctx_ada, st_ada = sector_states(m, g, φ₀, Ts; adapted=true)
let st_res = resum_seeds(ctx_pre, st_pre, Ts, 1/32)       # check that the seeds are actually resummed
  d = maximum(norm(st_res[ℓ][end] - st_pre[ℓ][end]) for ℓ in sΓ)
  @printf("resummation check (δ = 1/32, T = %.0f): ‖Y_res − Y‖ = %.3e\n", Ts[end], d)
  d > 0 || error("resum_seeds did not modify the Γ seeds")
end
for ℓ in sΓ
  @printf("seed in sector E = %+.0f: ‖φ_in^{2}(0)‖ = %.3e\n", m.E[ℓ], Kekule.field_norm(g, st_pre[ℓ][1][2ctx_pre[ℓ].n+1:end]))
end

save_table("kekule_scatter_params", ["Delta0", "w", "winding", "zeta0", "sigma", "X0", "b", "Tmax", "R", "L1", "L2", "N1", "N2"],
           [Δ₀], [w], [wind], [ζ₀[1]], [σ], [X0[1]], [X0[2]], [Ts[end]], [R], [L[1]], [L[2]], [N[1]], [N[2]]; overwrite=true)
save_table("kekule_scatter_tsnap", ["T"], Tsnap; overwrite=true)
save_table("kekule_scatter_x1", ["X1"], g.x[1]; overwrite=true)
save_table("kekule_scatter_x2", ["X2"], g.x[2]; overwrite=true)

tablename(name, n) = "kekule_scatter_errors_$(name)_$n"
for δ in δs
  n = round(Int, 1/δ)
  todo = [name for name in ("plain", "resummed", "adapted") if !isfile(joinpath(DATADIR, tablename(name, n) * ".tsv"))]
  isempty(todo) && (println("δ = 1/$n: done, skipping"); continue)
  t0 = time()
  h = HoneycombTorus(g, δ)
  H = lattice_hamiltonian(m, h)
  st_res = resum_seeds(ctx_pre, st_pre, Ts, δ)
  ψ_pre = any(∈(todo), ("plain", "resummed")) ? micro_evolve(H, to_lattice(g, h, φ₀), Ts ./ δ) : nothing
  ψ_ada = "adapted" in todo ? micro_evolve(H, to_lattice(g, h, reconstruct_fields(ctx_ada, st_ada, 1, 0.0, δ, 3)), Ts ./ δ) : nothing
  @printf("δ = 1/%d: %d sites, lattice runs %.0f s (computing %s)\n", n, size(H, 1), time() - t0, join(todo, ", "))
  for (name, ctx, st, ψs) in (("plain", ctx_pre, st_pre, ψ_pre), ("resummed", ctx_pre, st_res, ψ_pre),
                              ("adapted", ctx_ada, st_ada, ψ_ada))
    name in todo || continue
    cols, header = Any[Ts], ["T"]
    lat = Float64[]
    Us = [from_lattice(g, h, ψ) for ψ in ψs]
    Ũs = [reconstruct_fields(ctx, st, k, T, δ, 3) for (k, T) in enumerate(Ts)]
    for (gname, ls) in groups
      e = [relerr(Pg(ls, Us[k] .- Ũs[k]), Pg(ls, Us[k])) for k in eachindex(Ts)]
      push!(cols, e); push!(header, gname)
      @printf("   %-9s %-6s rel. error: %s\n", name, gname, join((@sprintf("%.2e", x) for x in e), " "))
    end
    push!(cols, [norm(to_lattice(g, h, Ũs[k]) - ψs[k]) / norm(ψs[k]) for k in eachindex(Ts)]); push!(header, "lattice_total")
    push!(cols, [Kekule.field_norm(g, Pg(sΓ, Us[k])) for k in eachindex(Ts)]); push!(header, "gamma_norm_micro")
    push!(cols, [Kekule.field_norm(g, Pg(sΓ, Ũs[k])) for k in eachindex(Ts)]); push!(header, "gamma_norm_reduced")
    save_table(tablename(name, n), header, cols...)
    if δ == δsnap && name != "plain"
      for T in Tsnap
        k = findfirst(==(T), Ts)
        for (gname, ls) in groups
          save_matrix(@sprintf("kekule_scatter_%s_T%02d_%s_full", name, round(Int, T), gname), amp(Pg(ls, Us[k])))
          save_matrix(@sprintf("kekule_scatter_%s_T%02d_%s_reduced", name, round(Int, T), gname), amp(Pg(ls, Ũs[k])))
        end
      end
    end
  end
end
