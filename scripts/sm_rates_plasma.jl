# Rates up to p = 3 (Section SM5.2, Figure SM1) for the cold plasma interface of Section 4.4 (plasma_interface_setup.jl,
# k_z = 0.4). b_j = 0 for j ≥ 1, so ℍ₁ = -P𝐇₀a♯𝐇₀P and ℍ₂ = P𝐇₀a♯𝐇₀a♯𝐇₀P − Re(P𝐇₀P𝐇₀(a♯)²𝐇₀P)
# (Remark rem:rH_expansion); Theorem prop:rH applies by Proposition prop:pde_class and Remark
# rem:pde_class_gain. Relative L² errors at every T (the c1p2, c2, c3 errors of the same setup are in
# output/data_interface_kz0.4):
#   rH2, rH3  Theorem prop:rH with p = 2, 3 (Constructions.rH_*), vs the microscopic runs from the
#             dressed data Π^δφ₀ of order 2, 3 (Lemma lem:Pi_S)
#
#   BANDRED_DATADIR=output/data_sm julia --project=. -t auto scripts/sm_rates_plasma.jl

include(joinpath(@__DIR__, "plasma_interface_setup.jl"))
Ts = collect(0.0:1.0:20.0)
δs = [1/16, 1/32, 1/64, 1/128, 1/256]

S_ada = sector_solution(m, g, φ₀, [0.0]; seeds=:none)
relerr(a, b) = field_norm(g, a .- b) / field_norm(g, b)
for δ in δs
  n = round(Int, 1/δ)
  tab = "sm_rates_plasma_$n"
  isfile(joinpath(DATADIR, tab * ".tsv")) && (println("δ = 1/$n: done, skipping"); continue)
  t0 = time()
  d2, d3 = slaving(M, s, φ₀, δ), slaving3(M, s, φ₀, δ)
  dd = field_norm(g, d2 .- dressed_data(m, S_ada[1], δ)) / field_norm(g, φ₀)
  dd < 1e-12 || error("dressed datum mismatch: $dd")
  U2 = micro_evolve(m, g, δ, d2, Ts)
  U3 = micro_evolve(m, g, δ, d3, Ts)
  w2 = hermitian_flow(rH_generator(M, s, δ; p=2), rH_datum(M, s, φ₀, δ; p=2), Ts)
  w3 = hermitian_flow(rH_generator(M, s, δ; p=3), rH_datum(M, s, φ₀, δ; p=3), Ts)
  rH2 = [relerr(rH_field(M, s, w2[k], T, δ; p=2), U2[k]) for (k, T) in enumerate(Ts)]
  rH3 = [relerr(rH_field(M, s, w3[k], T, δ; p=3), U3[k]) for (k, T) in enumerate(Ts)]
  @printf("δ = 1/%-3d %.0f s\n", n, time() - t0)
  for (k, T) in enumerate(Ts)
    T in (1.0, 5.0, 10.0, 20.0) && @printf("   T = %4.1f  rH2 %.2e  rH3 %.2e\n", T, rH2[k], rH3[k])
  end
  save_table(tab, ["T", "rH2", "rH3"], Ts, rH2, rH3)
end
