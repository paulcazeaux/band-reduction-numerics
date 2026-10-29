# Shared setup of the plasma ramp experiment (plasma_ramp_compare.jl, sm_allsectors_plasma.jl):
# model, ramp profile, initial data on the upper branch of D₋. The paper uses PLASMA_KZ=0.4
# PLASMA_OMAX=1.2 (see run_all.sh); the defaults are not used.

include(joinpath(@__DIR__, "..", "src", "BandReduction.jl"))
include(joinpath(@__DIR__, "..", "src", "Plasma.jl"))
using .Plasma, LinearAlgebra, Printf, FFTW
include(joinpath(@__DIR__, "..", "src", "DataIO.jl"))

L, N = 16.0, 127
kz = parse(Float64, get(ENV, "PLASMA_KZ", "0.8"))            # k_z/Ω (Ω = 1)
ωmax = parse(Float64, get(ENV, "PLASMA_OMAX", "1.0"))         # plateau height
Xr = 4.0                                                     # ramp position
ζ₀, σ, X0 = 2.0, 2.0, -3.0                # momentum, width and centre of the data
Xfar = 7.0                                # "transmitted" region X₁ > Xfar

ramp(x) = (1 + tanh(x))/2
p = PlasmaParams(kz = kz, ω̃ = (X1, X2) -> ωmax * ramp(X1 - Xr) * ramp(2(12 - X1)))
m = PlasmaModel(p)
g = Grid2D(m, L, N)
Ψ, D₋ = paper_matrices(m)
iE(E) = findmin(abs.(m.E .- E))[2]
s, sm, s0 = iE(m.ω₋), iE(-m.ω₋), iE(0.0)
RL = [iE(E) for E in m.E if abs(abs(E) - m.ω₋) > 1e-6 && abs(E) > 1e-6]
N₋ = (m.ω₋/(p.Ω - m.ω₋))^2 + 1 + p.kz^2/m.ω₋^2
α = 2m.ω₋*sqrt(N₋)/p.kz
c₊ = 2m.ω₋/((p.Ω - m.ω₋)*N₋)             # 2β/α²: band bottom of the partner is c₊ ω̃
@printf("α = %.4f, 2β/α² = %.4f; |ζ₀|/α = %.3f; reflection window (%.3f, %.3f), ω_max = %.2f\n",
        α, c₊, ζ₀/α, ζ₀/α, ζ₀/α/c₊, ωmax)

# Data: upper branch of D₋ at ω̃ = 0, mode by mode
env = exp.(-((g.X1 .- X0).^2 .+ g.X2.^2) ./ (2σ^2)) .* cis.(ζ₀ .* g.X1)
ĝ = fft(env)
c = zeros(ComplexF64, 2, N, N)
for j in 1:N, i in 1:N
  c[:, i, j] = ĝ[i, j] .* eigen(Hermitian(D₋(0.0, g.k1[i, j], g.k2[i, j]))).vectors[:, 2]
end
φ₀ = vec(Ψ * reshape(ifft(c, (2, 3)), 2, :))
φ₀ ./= field_norm(g, φ₀)

P(ℓ, u) = Plasma.pointwise(m.P[ℓ], g, u)
H0(u) = Plasma.apply_H0(m, g, u)
amp(u) = vec(sqrt.(sum(abs2, reshape(u, 9, :), dims=1)))
far(u) = (w = copy(u); W = reshape(w, 9, N, N); W[:, g.X1[:, 1] .≤ Xfar, :] .= 0; w)
