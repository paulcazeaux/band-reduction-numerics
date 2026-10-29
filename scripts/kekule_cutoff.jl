# The frequency cutoff of Section 2.3 (Theorem prop:rH, Corollary cor:rH_eps; Section SM5.5, Figure SM4)
# on the Kekulé zero mode of Section 4.3 (vortex and torus of setup A2, environment in run_all.sh).
# In the Dirac sector S₁ = 0, ℍ₁ = P₀𝐇₁P₀ (trigonal warping, of order two in ζ) and
# S₂ = -a♯𝐇₁P₀: both are unbounded, and the construction of prop:rH with p = 2 uses their
# truncations b_j^ε = χ_ε b_j χ_ε, χ_ε(ζ) = χ(ε|ζ|), χ = 1 on [0, 1], 0 on [2, ∞) (smooth):
#   ψ^ε = (P + δ²S₂^ε) e^{-iT(ℍ₀ + δℍ₁^ε)} φ₀      (𝒢 = P + O(δ⁴), ℍ₀ = P₀𝐇₀P₀ uncut as in eq:def_rH)
# compared with the lattice run from the uncut dressed datum (P + δ²S₂⁰)φ₀ (last statement of
# cor:rH_eps). Cutoff frequency κ = 1/ε:
#   sweep  δ = 1/32, κ = r₅₀·2^j, j = -2:0.5:3 (r_q: radius containing q% of the Fourier mass of φ₀)
#   theta  ε = ε₀δ^θ, θ ∈ {0.1, 0.25, 0.4}, with κ = r₉₀ at δ = 1/8; plus the uncut construction
# and the radial Fourier mass of φ₀ (for the figure).
#
#   KEK_*=... BANDRED_DATADIR=output/data_sm julia --project=. -t auto scripts/kekule_cutoff.jl  (see run_all.sh)

include(joinpath(@__DIR__, "kekule_scatter_setup.jl"))
include(joinpath(@__DIR__, "..", "src", "Constructions.jl"))
using .Constructions, KrylovKit

Ts = collect(0.0:1.0:9.0)
δs = [1/8, 1/16, 1/32, 1/64]
δsweep = 1/32
θs = [0.1, 0.25, 0.4]
foreach(δ -> HoneycombTorus(g, δ), δs)

s0 = findfirst(E -> abs(E) < 1e-8, m.E)
ashs = [Kekule.ash(m, ℓ) for ℓ in eachindex(m.E)]
M = ReducedModel((i, u) -> Kekule.apply_b(m, g, i, u), (ℓ, u) -> Kekule.pointwise(m.P[ℓ], u),
                 (ℓ, u) -> Kekule.pointwise(ashs[ℓ], u), m.E)
P0 = m.P[s0]
H00(u) = Kekule.pointwise(P0, Kekule.apply_b(m, g, 0, Kekule.pointwise(P0, u)))
fnorm(u) = Kekule.field_norm(g, u)

# zero mode, exactly as in kekule_zero_mode.jl
guess = Kekule.pointwise(P0, vec(ComplexF64[0, 1, 0.5im, 0, 0.4, -0.3] .* reshape(exp.(-(X1.^2 .+ X2.^2)/2), 1, :)))
zm, _ = exponentiate(u -> H00(H00(u)), -60.0, guess; ishermitian=true, tol=1e-12, krylovdim=60)
zm ./= fnorm(zm)
@printf("zero mode residual ‖H₀₀φ‖ = %.2e\n", fnorm(H00(zm)))

# smooth cutoff and Fourier multiplier on 6-component fields
fexp(x) = x > 0 ? exp(-1/x) : 0.0
χ(s) = s ≤ 1 ? 1.0 : s ≥ 2 ? 0.0 : fexp(2 - s) / (fexp(2 - s) + fexp(s - 1))
Kabs = sqrt.(g.K1.^2 .+ g.K2.^2)
function χop(ε)
  mult = reshape(χ.(ε .* Kabs), 1, g.N...)
  return u -> vec(g.plan \ (mult .* (g.plan * reshape(u, 6, g.N...))))
end

# radial Fourier mass of the zero mode
Ẑ = g.plan * reshape(zm, 6, g.N...)
mass = vec(sum(abs2, Ẑ, dims=1)); mass ./= sum(mass)
kr = vec(Kabs)
o = sortperm(kr); cm = cumsum(mass[o])
rq(q) = kr[o][findfirst(≥(q), cm)]
r50, r90, r99 = rq(0.5), rq(0.9), rq(0.99)
@printf("zero-mode Fourier radii: r50 %.2f, r90 %.2f, r99 %.2f (grid max %.1f)\n", r50, r90, r99, maximum(kr))
edges = collect(0.0:0.1:min(maximum(kr), 12.0))
dens = [sum(mass[(kr .≥ edges[i]) .& (kr .< edges[i+1])]) / (edges[i+1] - edges[i]) for i in 1:length(edges)-1]
save_table("sm_cutoff_spectrum", ["k", "density"], (edges[1:end-1] .+ edges[2:end]) ./ 2, dens; overwrite=true)
save_table("sm_cutoff_params", ["r50", "r90", "r99", "deltasweep"], [r50], [r90], [r99], [δsweep]; overwrite=true)

relerr(a, b) = norm(a - b) / norm(b)
"Errors at all Ts of the cut construction (ε; ε = 0: uncut) against the lattice states ψ."
function cut_errors(ε, δ, h, ψ)
  Mε = ε == 0 ? M : cutoff_model(M, χop(ε))
  w = hermitian_flow(rH_generator(Mε, s0, δ; p=2, M0=M), rH_datum(Mε, s0, zm, δ; p=2), Ts)
  return [relerr(to_lattice(g, h, rH_field(Mε, s0, w[k], T, δ; p=2)), ψ[k]) for (k, T) in enumerate(Ts)]
end

ε₀(θ) = (1/8)^(-θ) / r90                    # κ = 1/(ε₀δ^θ) = r90 at δ = 1/8
for δ in δs
  n = round(Int, 1/δ)
  tab = "sm_cutoff_theta_$n"
  isfile(joinpath(DATADIR, tab * ".tsv")) && (println("δ = 1/$n: done, skipping"); continue)
  t0 = time()
  h = HoneycombTorus(g, δ)
  H = lattice_hamiltonian(m, h)
  ψ = Kekule.micro_evolve(H, to_lattice(g, h, slaving(M, s0, zm, δ)), Ts ./ δ)
  cols = [cut_errors(0.0, δ, h, ψ)]
  for θ in θs
    push!(cols, cut_errors(ε₀(θ) * δ^θ, δ, h, ψ))
  end
  @printf("δ = 1/%-3d %d sites, %.0f s;  T = 9: uncut %.2e, θ = %s: %s (κ = %s)\n", n, size(H, 1), time() - t0,
          cols[1][end], θs, join([@sprintf("%.2e", c[end]) for c in cols[2:end]], ", "),
          join([@sprintf("%.2f", 1/(ε₀(θ)*δ^θ)) for θ in θs], ", "))
  save_table(tab, ["T", "uncut", "theta0.1", "theta0.25", "theta0.4"], Ts, cols...)
  if δ == δsweep && !isfile(joinpath(DATADIR, "sm_cutoff_sweep.tsv"))
    κs = r50 .* 2.0 .^ (-2:0.5:3)
    e9 = [cut_errors(1/κ, δ, h, ψ)[end] for κ in κs]
    for (κ, e) in zip(κs, e9)
      @printf("   sweep κ = %6.2f (κ/r50 = %5.2f): error at T = 9 %.3e\n", κ, κ/r50, e)
    end
    save_table("sm_cutoff_sweep", ["kappa", "error_T9", "uncut_T9"], κs, e9, fill(cols[1][end], length(κs)))
  end
end
