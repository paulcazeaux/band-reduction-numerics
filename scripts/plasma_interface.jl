# Cold plasma (Section 4.4, Figure 3): a wave packet on the topological interface mode.
# ω̃ changes sign across X₁ = 0: ω̃(X) = ω_m tanh((L/π) sin(πX₁/L)/w) ≈ ω_m tanh(X₁/w) near the
# interface (periodic; the second interface at X₁ = ±L carries the opposite chirality). The mass
# of H_{0ω₋} changes sign with ω̃, and the Dirac operator has one chiral mode per interface.
# Data: Σ_{ζ₂} g(ζ₂) e^{iζ₂(X₂ - X₂⁰)} ψ_{ζ₂}(X₁), with ψ_{ζ₂} the in-gap eigenvector of the 1D
# operator H_{0ω₋}(ζ₂) localized at X₁ = 0, in the basis (Ψ₁, Ψ₂) of Ran P_{ω₋}.
# Relative L² errors at every T:
#   c1p1, c1p2  thm:main_higher_order, prescribed data, p = 1, 2 (all seeds)
#   c2          def:single, band-adapted data, p = 2
#   c3          reduced model H_{0ω₋} + δΣ_{ω₋} with the slaving map
# plus the centroid of the main-sector amplitude and, at δ = 1/64, snapshots at T = 0 and T★.
#
#   BANDRED_DATADIR=output/data_interface_kz0.4 julia --project=. -t auto scripts/plasma_interface.jl

include(joinpath(@__DIR__, "plasma_interface_setup.jl"))
Ts = collect(0.0:1.0:20.0)
δs = [1/16, 1/32, 1/64, 1/128, 1/256]
δsnap = 1/64

@time S_pre = sector_solution(m, g, φ₀, Ts)
@time S_ada = sector_solution(m, g, φ₀, Ts; seeds=:none)

save_table("plasma_interface_params", ["kz", "omega_m", "w", "zeta0", "sigma_zeta", "X20", "L", "N", "gap"],
           [kz], [ωm], [w], [ζ0], [σζ], [X20], [L], [N], [mgap]; overwrite=true)

amp(u) = vec(sqrt.(sum(abs2, reshape(u, 9, :), dims=1)))
centroid(u) = (a = amp(P(s, u)).^2; (sum(a .* vec(g.X1)), sum(a .* vec(g.X2))) ./ sum(a))
relerr(a, b) = field_norm(g, a .- b) / field_norm(g, b)
tablename(n) = "plasma_interface_errors_$n"
for δ in δs
  n = round(Int, 1/δ)
  isfile(joinpath(DATADIR, tablename(n) * ".tsv")) && (println("δ = 1/$n: done, skipping"); continue)
  t0 = time()
  U_ada0 = slaving(M, s, φ₀, δ)
  d = field_norm(g, U_ada0 .- dressed_data(m, S_ada[1], δ)) / field_norm(g, φ₀)
  d < 1e-12 || error("dressed datum mismatch: $d")
  U_pre = micro_evolve(m, g, δ, φ₀, Ts)
  U_ada = micro_evolve(m, g, δ, U_ada0, Ts)
  ws = resummed_states(M, s, φ₀, Ts, δ)
  e = zeros(length(Ts), 6)
  for (k, T) in enumerate(Ts)
    e[k, 1] = relerr(reconstruct(m, S_pre[k], δ, 1), U_pre[k])
    e[k, 2] = relerr(reconstruct(m, S_pre[k], δ, 2), U_pre[k])
    e[k, 3] = relerr(reconstruct(m, S_ada[k], δ, 2), U_ada[k])
    e[k, 4] = relerr(resummed_field(M, s, ws[k], T, δ), U_ada[k])
    e[k, 5], e[k, 6] = centroid(U_ada[k])
  end
  @printf("δ = 1/%-3d %.0f s\n", n, time() - t0)
  for (k, T) in enumerate(Ts)
    T in (1.0, 5.0, 10.0, 20.0) && @printf("   T = %4.1f  c1p1 %.2e  c1p2 %.2e  c2 %.2e  c3 %.2e  centroid (%.2f, %.2f)\n", T, e[k, :]...)
  end
  save_table(tablename(n), ["T", "c1p1", "c1p2", "c2", "c3", "X1c", "X2c"], Ts, eachcol(e)...)
  if δ == δsnap
    for T in (0.0, Ts[end])
      kk = findfirst(==(T), Ts)
      save_matrix(@sprintf("plasma_interface_T%02d_full", round(Int, T)), reshape(amp(P(s, U_ada[kk])), N, N))
      save_matrix(@sprintf("plasma_interface_T%02d_reduced", round(Int, T)), reshape(amp(P(s, resummed_field(M, s, ws[kk], T, δ))), N, N))
    end
    save_table("plasma_interface_x", ["X"], g.X1[:, 1]; overwrite=true)
  end
end
