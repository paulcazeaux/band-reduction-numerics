module Plasma
# Magnetized cold plasma, Section SM4 (sec:plasma).
#
# Symbol (eq:plasma_symbol_full), ψ = (v, E, B) ∈ ℂ⁹, ξ = (ξ₁, ξ₂, k_z):
#   a = [iΩ ê_z×  -iω_p  0; iω_p  0  -ξ×; 0  ξ×  0],   (ξ×)_{jk} = ε_{jlk} ξ_l.
# It is exactly affine (eq:plasma_affine): with ω_p = ω₋ + δω̃(δx) and K = (0, 0, k_z),
#   a_δ(x, ξ) = a⁰ + δ ω̃(δx) B + ξ₁C₁ + ξ₂C₂,     b₀(X, ζ) = ω̃(X) B + ζ₁C₁ + ζ₂C₂.
# Writing the microscopic solution as ψ(t, x) = δ U(δt, δx), the microscopic problem becomes
#   i∂_T U = (a⁰/δ + H₀) U,     H₀ = Op^w b₀ = ω̃(X) B + C₁D₁ + C₂D₂,
# on the same slow grid as the macroscopic problem, with ‖ψ(t)‖_{L²(dx)} = ‖U(T)‖_{L²(dX)}.
# The construction of Sec. 2 (eq:def_phout, eq:def_phin) is implemented generically, with the
# spectral projections of a⁰ computed numerically; nothing from Sec. 5.3–5.4 is hard-coded.

using LinearAlgebra, FFTW, KrylovKit
using ..BandReduction: propagate

export PlasmaParams, crossing_frequency, PlasmaModel, sectors, Grid2D, field_norm,
       micro_evolve, SectorSolution, sector_solution, resum_seeds, reconstruct, dressed_data, paper_matrices

Base.@kwdef struct PlasmaParams
  Ω::Float64 = 1.0
  kz::Float64 = 0.8
  ω̃::Function = (X1, X2) -> 0.5 * (1 - 2exp(-X1^2/9))     # mass changes sign at |X₁| ≈ 2.5
  c::Vector{ComplexF64} = ComplexF64[1, 0.5im]             # data c₁Ψ₁ + c₂Ψ₂ in the sector ω₋
  φ_env::Function = (X1, X2) -> exp(-(X1^2 + X2^2)/4) * cis(X2)
end

"ω₋ = (k_z/2)(√(k_z²/Ω² + 4) - k_z/Ω), the solution of eq:def_omega_minus."
crossing_frequency(p::PlasmaParams) = p.kz/2 * (sqrt(p.kz^2/p.Ω^2 + 4) - p.kz/p.Ω)

cross(w) = ComplexF64[0 -w[3] w[2]; w[3] 0 -w[1]; -w[2] w[1] 0]   # (w×)v = w × v

struct PlasmaModel
  p::PlasmaParams
  ω₋::Float64
  a0::Matrix{ComplexF64}
  B::Matrix{ComplexF64}
  C::NTuple{2, Matrix{ComplexF64}}
  E::Vector{Float64}                   # distinct eigenvalues of a⁰
  P::Vector{Matrix{ComplexF64}}        # spectral projections
end

function PlasmaModel(p::PlasmaParams)
  ω₋ = crossing_frequency(p)
  Z, I3 = zeros(ComplexF64, 3, 3), Matrix{ComplexF64}(I, 3, 3)
  kzx = cross([0, 0, p.kz])
  a0 = [im*p.Ω*cross([0, 0, 1])  -im*ω₋*I3  Z; im*ω₋*I3  Z  -kzx; Z  kzx  Z]
  B = [Z -im*I3 Z; im*I3 Z Z; Z Z Z]
  C = ntuple(j -> (e = cross(I3[:, j]); [Z Z Z; Z Z -e; Z e Z]), 2)
  F = eigen(Hermitian(a0))
  groups = Vector{Vector{Int}}()
  for i in eachindex(F.values)
    if !isempty(groups) && abs(F.values[i] - F.values[groups[end][1]]) < 1e-8
      push!(groups[end], i)
    else
      push!(groups, [i])
    end
  end
  E = [mean(F.values[g]) for g in groups]
  P = [F.vectors[:, g] * F.vectors[:, g]' for g in groups]
  return PlasmaModel(p, ω₋, a0, B, C, E, P)
end
mean(v) = sum(v)/length(v)

"Index of the sector with eigenvalue E (e.g. ω₋, -ω₋, 0)."
sector(m::PlasmaModel, E) = findmin(abs.(m.E .- E))[2]
sectors(m::PlasmaModel) = m.E

"a♯_ℓ = Σ_{ℓ'≠ℓ} P_ℓ'/(E_ℓ' - E_ℓ)."
ash(m::PlasmaModel, ℓ) = sum(m.P[k] / (m.E[k] - m.E[ℓ]) for k in eachindex(m.E) if k != ℓ)

"""
The paper's basis (Ψ₁, Ψ₂) of Ran P_{ω₋} (eq:evecs) and the macroscopic symbol D₋ of
eq:D_minus, returned as functions of (ω̃, ζ₁, ζ₂) for comparison with P b₀ P.
"""
function paper_matrices(m::PlasmaModel)
  Ω, kz, ω = m.p.Ω, m.p.kz, m.ω₋
  ez, ep = ComplexF64[0, 0, 1], ComplexF64[1, im, 0]/√2
  N₋ = (ω/(Ω - ω))^2 + 1 + kz^2/ω^2
  Ψ1 = vcat(ez, im*ez, zeros(3))/√2
  Ψ2 = vcat(im*ω/(Ω - ω)*ep, ep, -im*kz/ω*ep)/√N₋
  D₋(w, ζ1, ζ2) = (ζ = ζ1 + im*ζ2;
    ComplexF64[w  im*kz*ζ/(2ω*√N₋); -im*kz*conj(ζ)/(2ω*√N₋)  -2ω*w/((Ω - ω)*N₋)])
  return [Ψ1 Ψ2], D₋
end

########################################
# 2D periodic grid, 9-component fields #
########################################

struct Grid2D
  L::Float64
  N::Int
  X1::Matrix{Float64}
  X2::Matrix{Float64}
  k1::Matrix{Float64}
  k2::Matrix{Float64}
  ω̃::Matrix{Float64}
  plan
end

function Grid2D(m::PlasmaModel, L::Real, N::Int)
  isodd(N) || throw(ArgumentError("use an odd number of points"))
  x = collect(-L .+ (0:N-1) .* (2L/N))
  k = (π/L) .* fftfreq(N, N)
  X1, X2 = x .* ones(1, N), ones(N) .* x'
  k1, k2 = k .* ones(1, N), ones(N) .* k'
  plan = plan_fft(zeros(ComplexF64, 9, N, N), (2, 3); flags=FFTW.MEASURE)
  return Grid2D(L, N, X1, X2, k1, k2, m.p.ω̃.(X1, X2), plan)
end

field(g::Grid2D, u::AbstractVector) = reshape(u, 9, g.N, g.N)
"L²(dX) norm of a 9-component field."
field_norm(g::Grid2D, u) = norm(u) * (2g.L/g.N)
"Constant 9×9 matrix acting pointwise."
pointwise(A::AbstractMatrix, g::Grid2D, u) = vec(A * reshape(u, 9, :))

"H₀u = ω̃(X) B u + C₁D₁u + C₂D₂u."
function apply_H0(m::PlasmaModel, g::Grid2D, u::AbstractVector)
  û = reshape(g.plan * field(g, u), 9, :)
  ŵ = (m.C[1] * û) .* reshape(g.k1, 1, :) .+ (m.C[2] * û) .* reshape(g.k2, 1, :)
  w = g.plan \ reshape(ŵ, 9, g.N, g.N)
  return vec(w) .+ vec((m.B * reshape(u, 9, :)) .* reshape(g.ω̃, 1, :))
end

"Microscopic evolution i∂_T U = (a⁰/δ + H₀)U, returned at the slow times Ts."
function micro_evolve(m::PlasmaModel, g::Grid2D, δ::Real, U₀::AbstractVector, Ts::AbstractVector; tol=1e-11)
  G(u) = pointwise(m.a0 ./ δ, g, u) .+ apply_H0(m, g, u)
  return propagate_op(G, U₀, Ts; hermitian=true, tol=tol)
end

"Like BandReduction.propagate, for an operator given as a function."
function propagate_op(A, u₀::AbstractVector, Ts::AbstractVector; hermitian=false, tol=1e-11)
  us = Vector{Vector{ComplexF64}}(undef, length(Ts))
  u, Tprev = ComplexF64.(u₀), 0.0
  for (i, T) in enumerate(Ts)
    if T > Tprev
      u, info = exponentiate(A, -im*(T - Tprev), u; ishermitian=hermitian, tol=tol, krylovdim=40)
      info.converged ≥ 1 || @warn "Krylov exponentiation did not converge" info
    end
    us[i], Tprev = copy(u), T
  end
  return us
end

########################################
# Macroscopic construction, p ≤ 2      #
########################################

"""
Solution of the construction of Sec. 2 with data φ₀ ∈ Ran P_s, at slow time T. For every
sector ℓ it stores φ⁰_ℓ, φ¹_ℓ = φ_in^{1,ℓ} + φ_out^{1,ℓ} and φ²_ℓ = φ_out^{2,ℓ} (φ_in^{2,ℓ} = 0
for p = 2).
"""
struct SectorSolution
  T::Float64
  φ⁰::Vector{Vector{ComplexF64}}
  φ¹out::Vector{Vector{ComplexF64}}
  φ¹in::Vector{Vector{ComplexF64}}
  φ²::Vector{Vector{ComplexF64}}
end

"""
`seeds`: which sectors ℓ ≠ s receive the redistributed data φ_in^{1,ℓ}(0) = -P_ℓ φ_out^{1,s}(0)
(eq:def_phin). `:all` is the construction of the theorem; `:none` is the band-adapted
construction of def:single; a vector of eigenvalues keeps only those sectors (e.g. [-ω₋, 0]).
"""
function sector_solution(m::PlasmaModel, g::Grid2D, φ₀::AbstractVector, Ts::AbstractVector; seeds=:all)
  s = sector(m, m.ω₋)
  L = length(m.E)
  H0(u) = apply_H0(m, g, u)
  Ps(u) = pointwise(m.P[s], g, u)
  as = ash(m, s)
  H0s(u) = Ps(H0(Ps(u)))
  n = length(φ₀)

  # i∂_T (φ⁰, φ_in^{1,s}) = (H0s φ⁰, H0s φ_in - P_s H0 a♯_s H0 φ⁰),  φ_in^{1,s}(0) = 0
  Aug(u) = (a = u[1:n]; b = u[n+1:end];
            vcat(H0s(a), H0s(b) .- Ps(H0(pointwise(as, g, H0(a))))))
  us = propagate_op(Aug, vcat(φ₀, zero(φ₀)), Ts)

  # seeds in the other sectors, each evolving with H_{0ℓ} = P_ℓ H0 P_ℓ
  φout0 = -pointwise(as, g, H0(φ₀))
  keep(ℓ) = seeds === :all ? true : seeds === :none ? false :
            any(abs(m.E[ℓ] - E) < 1e-8 for E in seeds)
  seeded = Dict{Int, Vector{Vector{ComplexF64}}}()
  for ℓ in 1:L
    (ℓ == s || !keep(ℓ)) && continue
    Pℓ(u) = pointwise(m.P[ℓ], g, u)
    seeded[ℓ] = propagate_op(u -> Pℓ(H0(Pℓ(u))), -Pℓ(φout0), Ts; hermitian=true)
  end

  return map(enumerate(Ts)) do (k, T)
    zero_ = zero(φ₀)
    φ⁰ = [ℓ == s ? us[k][1:n] : zero_ for ℓ in 1:L]
    φ¹in = [ℓ == s ? us[k][n+1:end] : get(seeded, ℓ, [zero_ for _ in Ts])[k] for ℓ in 1:L]
    φ¹out = [ℓ == s ? -pointwise(as, g, H0(φ⁰[s])) : zero_ for ℓ in 1:L]
    φ² = map(1:L) do ℓ
      aℓ = ash(m, ℓ)
      if ℓ == s   # -a♯_s [a♯_s H0 H0s φ⁰ + H0 φ¹]
        -pointwise(aℓ, g, pointwise(aℓ, g, H0(H0s(φ⁰[s]))) .+ H0(φ¹in[s] .+ φ¹out[s]))
      else        # -a♯_ℓ H0 φ_in^{1,ℓ}
        -pointwise(aℓ, g, H0(φ¹in[ℓ]))
      end
    end
    SectorSolution(T, φ⁰, φ¹out, φ¹in, φ²)
  end
end

"""
Resummed variant of a prescribed-data solution S (times starting at T = 0): the packets seeded in
the sectors ℓ ≠ ω₋ evolve with the Schur-complement Hamiltonian H_{0ℓ} + δΣ_ℓ,
Σ_ℓ = -P_ℓ H₀ a♯_ℓ H₀ P_ℓ (ℍ₁ of rem:rH_expansion; exact here since b_j = 0 for j ≥ 1), instead of H_{0ℓ}
alone. The difference is O(δ²T), within the accuracy of p = 2, but it restores the O(δ) phase
and dispersion of the seeds that the p = 2 construction drops (they would enter φ_in^{2,ℓ}).
"""
function resum_seeds(m::PlasmaModel, g::Grid2D, S::Vector{SectorSolution}, δ::Real)
  S[1].T == 0 || throw(ArgumentError("the solution must start at T = 0"))
  s = sector(m, m.ω₋)
  Ts = [x.T for x in S]
  H0(u) = apply_H0(m, g, u)
  out = [SectorSolution(x.T, x.φ⁰, x.φ¹out, copy(x.φ¹in), copy(x.φ²)) for x in S]
  for ℓ in eachindex(m.E)
    (ℓ == s || norm(S[1].φ¹in[ℓ]) == 0) && continue
    Pℓ(u) = pointwise(m.P[ℓ], g, u)
    aℓ = ash(m, ℓ)
    Heff(u) = (v = Pℓ(u); Pℓ(H0(v)) .- δ .* Pℓ(H0(pointwise(aℓ, g, H0(v)))))
    us = propagate_op(Heff, S[1].φ¹in[ℓ], Ts; hermitian=true)
    for k in eachindex(Ts)
      out[k].φ¹in[ℓ] = us[k]
      out[k].φ²[ℓ] = -pointwise(aℓ, g, H0(us[k]))
    end
  end
  return out
end

"""
U(T) = Σ_ℓ e^{-iE_ℓ T/δ}(φ⁰_ℓ + δφ¹_ℓ + δ²φ²_ℓ)(T) truncated at `order`; order 1 is the p = 1
construction φ⁰ + δφ_out^1 (rem:p_equals_one).
"""
function reconstruct(m::PlasmaModel, S::SectorSolution, δ::Real, order::Int)
  U = zero(S.φ⁰[1])
  for ℓ in eachindex(m.E)
    φ = copy(S.φ⁰[ℓ])
    order ≥ 1 && (φ .+= δ .* S.φ¹out[ℓ])
    order ≥ 2 && (φ .+= δ .* S.φ¹in[ℓ] .+ δ^2 .* S.φ²[ℓ])
    U .+= cis(-m.E[ℓ]*S.T/δ) .* φ
  end
  return U
end

"Band-adapted microscopic datum φ₀ + δφ̌_out^{1,s}(0) + δ²φ̌_out^{2,s}(0) (def:single, p = 2)."
dressed_data(m::PlasmaModel, S0::SectorSolution, δ::Real) = reconstruct(m, S0, δ, 2)

end
