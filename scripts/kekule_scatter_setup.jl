# Shared setup of the Kekulé vortex-scattering experiments (kekule_scatter.jl, kekule_conv.jl):
# vortex, torus, grid and the packet on the upper branch of the Dirac sector. Parameters from the
# environment (KEK_*; the paper's setup A2 is in run_all.sh); the data must vanish at the torus seam.

include(joinpath(@__DIR__, "..", "src", "Kekule.jl"))
using .Kekule, LinearAlgebra, Printf
include(joinpath(@__DIR__, "..", "src", "DataIO.jl"))

# Vortex and packet. The defaults are not used in the paper; setup A2 (Δ₀ = 1, w = 1, ζ₀ = 1.25,
# σ = 2.5, X₀ = (−5, 0), torus [−12√3, 12√3) × [−15, 15), 153 × 111, R = 9) is set through the
# environment in run_all.sh.
envf(k, d) = parse(Float64, get(ENV, k, string(d)))
Δ₀, w, R = envf("KEK_DELTA0", 0.5), envf("KEK_W", 1.0), envf("KEK_R", 7.5)
wind = round(Int, envf("KEK_S", 1))                  # winding of the vortex (±1)
ζ₀, σ, X0 = [envf("KEK_ZETA0", 2.0), 0.0], envf("KEK_SIGMA", 1.5), [envf("KEK_X0", -4.0), envf("KEK_B", 0.0)]
v = ComplexF64[1, 0.5im, 0.4, -0.3]                 # on (A₂, A₃, B₂, B₃) before projection
# torus [-L₁, L₁) × [-L₂, L₂), L₁ = KEK_L1N·√3/2 (KEK_L1N a multiple of 3; 2L₂/(3/2) even for δ = 2^{-k})
L = (envf("KEK_L1N", 15) * √3/2, envf("KEK_L2", 12.0))
N = (round(Int, envf("KEK_N1", 95)), round(Int, envf("KEK_N2", 95)))

p = KekuleParams(Δ = (X1, X2) -> Δ₀ * (X1 + wind*im*X2) / sqrt(w^2 + X1^2 + X2^2) * exp(-((X1^2 + X2^2)/R^2)^4))
m = KekuleModel(p)
g = RectGrid(m, L, N)
X1, X2 = g.x[1] .* ones(1, N[2]), ones(N[1]) .* g.x[2]'
env = exp.(-((X1 .- X0[1]).^2 .+ (X2 .- X0[2]).^2) ./ (2σ^2)) .* cis.(ζ₀[1] .* X1 .+ ζ₀[2] .* X2)
# the data must be periodic to machine precision: a non-negligible envelope at the seam gives a
# Gibbs tail that the p = 3 correctors amplify
seam = max(maximum(abs, env[[1, end], :]), maximum(abs, env[:, [1, end]]))
seam < 1e-7 || error("data envelope is $(seam) at the torus boundary: enlarge the torus or move/narrow the packet")
φ₀ = upper_branch_data(m, g, env, v, p.Δ(X0...))
φ₀ ./= Kekule.field_norm(g, φ₀)
