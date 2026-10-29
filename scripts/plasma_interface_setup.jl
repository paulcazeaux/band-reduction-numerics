# Shared setup of the plasma interface experiment (plasma_interface.jl, Section 4.4, and
# sm_rates_plasma.jl): model with ω̃ changing sign across X₁ = 0, the interface-mode wave packet φ₀
# in Ran P_ω₋, and the ReducedModel M (b_j = 0 for j ≥ 1). Defines L, N, kz, ωm, w, ζ0, σζ, X20, p,
# m, g, Ψ, D₋, s (= sector ω₋), mgap, φ₀, ashs, H0, P, M.

include(joinpath(@__DIR__, "..", "src", "BandReduction.jl"))
include(joinpath(@__DIR__, "..", "src", "Plasma.jl"))
include(joinpath(@__DIR__, "..", "src", "Constructions.jl"))
using .Plasma, .Constructions, LinearAlgebra, Printf, FFTW
include(joinpath(@__DIR__, "..", "src", "DataIO.jl"))

L, N = 16.0, 127
kz, ωm, w = 0.4, 1.5, 2.0
ζ0, σζ, X20 = 0.6, 0.2, 4.0

ω̃f(X1) = ωm * tanh((L/π) * sin(π*X1/L) / w)
p = PlasmaParams(kz=kz, ω̃=(X1, X2) -> ω̃f(X1))
m = PlasmaModel(p)
g = Grid2D(m, L, N)
Ψ, D₋ = paper_matrices(m)
s = Plasma.sector(m, m.ω₋)

# 1D operator H_{0ω₋}(ζ₂) on the X₁ grid in the basis (Ψ₁, Ψ₂): entries of D₋ (eq:D_minus) with
# ζ₁ → D₁ (constant coefficients, so no ordering issue) and ω̃ → ω̃(X₁)
x, k = g.X1[:, 1], g.k1[:, 1]
D1 = Matrix(Hermitian(ifft(k .* fft(Matrix{ComplexF64}(I, N, N), 1), 1)))
c12 = D₋(0.0, 1.0, 0.0)[1, 2]                    # i k_z/(2ω₋√N₋)
d22 = D₋(1.0, 0.0, 0.0)[2, 2]                    # -2ω₋/((Ω-ω₋)N₋)
W = Diagonal(ω̃f.(x))
Hζ(ζ2) = [Matrix(W) c12*(D1 + im*ζ2*I); conj(c12)*(D1 - im*ζ2*I) d22*Matrix(W)]
let S = D₋(0.3, 0.2, 0.7), c = c12
  norm(S - [0.3 c*(0.2 + 0.7im); conj(c)*(0.2 - 0.7im) d22*0.3]) < 1e-13 || error("D₋ entries mismatch")
end
# half-width of the gap common to both sides of the interface (band edges at ζ = 0 for ω̃ = ±ω_m)
mgap = minimum(abs, vcat(eigvals(Hermitian(D₋(ωm, 0.0, 0.0))), eigvals(Hermitian(D₋(-ωm, 0.0, 0.0)))))

ζ2s = g.k2[1, :]
C = zeros(ComplexF64, 2, N, N)
Eint = Float64[]; ζused = Float64[]
for (j, ζ2) in enumerate(ζ2s)
  wgt = exp(-(ζ2 - ζ0)^2 / (2σζ^2))
  wgt < 1e-12 && continue
  F = eigen(Hermitian(Hζ(ζ2)))
  loc = [sum(abs2, reshape(F.vectors[:, i], N, 2)[abs.(x) .< 4, :]) for i in 1:2N]
  cand = findall(i -> abs(F.values[i]) < 0.97mgap && loc[i] > 0.8, 1:2N)
  if isempty(cand)
    wgt > 1e-3 && error("no interface mode at ζ₂ = $ζ2 (weight $wgt)")
    continue
  end
  i = cand[argmax(loc[cand])]
  V = reshape(F.vectors[:, i], N, 2)
  i0 = argmin(abs.(x)); V .*= conj(V[i0, 1]) / abs(V[i0, 1])
  C[:, :, j] = permutedims(V, (2, 1)) .* (wgt * cis(-ζ2 * (X20 + L)))     # grid starts at -L
  push!(Eint, F.values[i]); push!(ζused, ζ2)
end
φ₀ = vec(Ψ * reshape(ifft(C, 3), 2, :))
φ₀ ./= field_norm(g, φ₀)
@printf("interface modes: %d values of ζ₂ in [%.2f, %.2f], E ∈ [%.3f, %.3f], bulk gap %.3f; group velocity ≈ %.3f\n",
        length(ζused), minimum(ζused), maximum(ζused), minimum(Eint), maximum(Eint), mgap,
        length(Eint) > 1 ? (Eint[end] - Eint[1]) / (ζused[end] - ζused[1]) : NaN)
seam = maximum(abs, reshape(φ₀, 9, N, N)[:, [1, N], :]) + maximum(abs, reshape(φ₀, 9, N, N)[:, :, [1, N]])
@printf("data off Ran P_ω₋: %.1e; at the seam: %.1e\n", field_norm(g, φ₀ .- Plasma.pointwise(m.P[s], g, φ₀)), seam / maximum(abs, φ₀))

ashs = [Plasma.ash(m, ℓ) for ℓ in eachindex(m.E)]
H0(u) = Plasma.apply_H0(m, g, u)
P(ℓ, u) = Plasma.pointwise(m.P[ℓ], g, u)
M = ReducedModel((i, u) -> i == 0 ? H0(u) : zero(u), P, (ℓ, u) -> Plasma.pointwise(ashs[ℓ], g, u), m.E)
