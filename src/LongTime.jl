module LongTime
# Long-time evaluation of the macroscopic constructions (supplement experiments on the range of
# validity and on flat vs dispersive sectors). The macroscopic generators are small (a few
# thousand unknowns), so instead of Krylov stepping over T ~ δ⁻¹…δ⁻² they are assembled as dense
# matrices on Ran P_ℓ and evaluated at any T in closed form:
#   * effective Hamiltonians (Hermitian or not): eigendecomposition;
#   * the order-2 hierarchy of thm:main_higher_order / def:single, whose generator on
#     Y = (φ⁰_ℓ, φ_in^{1,ℓ}) is block lower triangular [A 0; B A] with A = H_{0ℓ}:
#     e^{-iT[A 0; B A]} = [e^{-iTA} 0; C(T) e^{-iTA}], C(T) = V (Ṽ*BṼ ∘ F(T)) V*, where
#     F_jk = (e^{-iTλ_j} - e^{-iTλ_k})/(λ_j - λ_k) is the divided difference (Daleckii–Krein).
# Also: the construction of Theorem prop:rH at p = 2,
#   ψ = (P+S) 𝒢^{-1/2} e^{-iTℍ̃} 𝒢^{1/2} φ₀,  𝒢^{±1/2} = P ± ½δ²S₁*S₁ + O(δ³),  ℍ̃ = H_{0ℓ} + δℍ₁,
# Sobolev ratios ‖∂_X U‖/‖U‖, and substepped Lanczos propagation on the lattice.

using LinearAlgebra, KrylovKit, FFTW
using ..Constructions

export sector_indices, dense_restricted, EffectiveFlow, flow, hierarchy_states_dense,
       lowdin_datum, lowdin_field, h1_ratio, evolve_long

"Indices of the coordinates of Ran P_ℓ in the flat field vector (P_ℓ is a coordinate projection)."
sector_indices(M::ReducedModel, ℓ, n::Int) = findall(!iszero, M.P(ℓ, ones(ComplexF64, n)))

"Dense matrix of the linear closure f on the coordinate subspace idx (inputs and outputs restricted)."
function dense_restricted(f::Function, n::Int, idx::Vector{Int})
  A = zeros(ComplexF64, length(idx), length(idx))
  e = zeros(ComplexF64, n)
  for (j, i) in enumerate(idx)
    e[i] = 1
    A[:, j] = f(e)[idx]
    e[i] = 0
  end
  return A
end

embed(n::Int, idx, v) = (u = zeros(ComplexF64, n); u[idx] = v; u)

"exp(-iTK) for a dense generator K on Ran P_ℓ, by eigendecomposition (K Hermitian or diagonalizable)."
struct EffectiveFlow
  n::Int
  idx::Vector{Int}
  λ::Vector{ComplexF64}
  V::Matrix{ComplexF64}
  Vinv::Matrix{ComplexF64}
  hermitian::Bool
end

function EffectiveFlow(f::Function, n::Int, idx::Vector{Int}; hermitian::Bool=true)
  K = dense_restricted(f, n, idx)
  if hermitian
    herr = norm(K - K') / norm(K)
    herr < 1e-10 || error("generator is not Hermitian (relative defect $herr)")
    F = eigen(Hermitian((K + K')/2))
    return EffectiveFlow(n, idx, ComplexF64.(F.values), F.vectors, Matrix(F.vectors'), true)
  else
    F = eigen(K)
    c = cond(F.vectors)
    c < 1e8 || @warn "ill-conditioned eigenvectors (cond = $c)"
    return EffectiveFlow(n, idx, F.values, F.vectors, inv(F.vectors), false)
  end
end

"w(T) = e^{-iTK} w₀ for each T in Ts (full-length field vectors)."
function flow(E::EffectiveFlow, w₀::AbstractVector, Ts::AbstractVector)
  c = E.Vinv * w₀[E.idx]
  return [embed(E.n, E.idx, E.V * (cis.(-T .* E.λ) .* c)) for T in Ts]
end

"Divided difference of λ ↦ e^{-iTλ} (real λ), stable for λ_j ≈ λ_k."
function divdiff(T, λj, λk)
  x = T * (λj - λk) / 2
  return -im * T * cis(-T * (λj + λk) / 2) * (abs(x) < 1e-8 ? 1.0 : sin(x) / x)
end

"""
States of the order-2 hierarchy (prescribed data, or band-adapted with `adapted = true`) at the
times Ts, in the format of `Constructions.hierarchy_states` (so `hierarchy_field` applies), computed
in closed form from the block-triangular structure of its generator.
"""
function hierarchy_states_dense(M::ReducedModel, φ₀::AbstractVector, Ts::AbstractVector; adapted::Bool=false)
  n, L, p = length(φ₀), length(M.E), 2
  ctxs = [Constructions.Ctx(M, ℓ, n, p) for ℓ in 1:L]
  comp(c, Y, j) = Constructions.comp(c, Y, j)
  Y0 = [vcat(M.P(ℓ, ComplexF64.(φ₀)), zeros(ComplexF64, n)) for ℓ in 1:L]
  if !adapted
    tot = sum(Constructions.phout(ctxs[ℓ′], Y0[ℓ′], 1) for ℓ′ in 1:L)
    for ℓ in 1:L
      comp(ctxs[ℓ], Y0[ℓ], 1) .= -M.P(ℓ, tot)
    end
  end
  states = map(1:L) do ℓ
    c, idx = ctxs[ℓ], sector_indices(M, ℓ, n)
    gen(Y) = Constructions.gen(c, Y)
    A = dense_restricted(u -> gen(vcat(u, zeros(ComplexF64, n)))[1:n], n, idx)
    B = dense_restricted(u -> gen(vcat(u, zeros(ComplexF64, n)))[n+1:2n], n, idx)
    # structural checks: [A 0; B A]
    v = randn(ComplexF64, length(idx))
    g2 = gen(vcat(zeros(ComplexF64, n), embed(n, idx, v)))
    norm(g2[1:n]) < 1e-12 * norm(v) || error("generator is not block lower triangular")
    norm(g2[n+1:2n][idx] - A * v) < 1e-10 * max(norm(A * v), norm(v)) || error("diagonal blocks differ")
    herr = norm(A - A') / max(norm(A), eps())      # A = 0 on a flat sector (b₀ = 0 there)
    herr < 1e-10 || error("H_{0ℓ} is not Hermitian ($herr)")
    F = eigen(Hermitian((A + A')/2))
    λ, V = F.values, F.vectors
    Bt = V' * B * V
    y0, y1 = V' * Y0[ℓ][1:n][idx], V' * Y0[ℓ][n+1:2n][idx]
    map(Ts) do T
      ph = cis.(-T .* λ)
      Fm = [divdiff(T, λ[j], λ[k]) for j in eachindex(λ), k in eachindex(λ)]
      z0 = ph .* y0
      z1 = ph .* y1 .+ (Bt .* Fm) * y0
      vcat(embed(n, idx, V * z0), embed(n, idx, V * z1))
    end
  end
  return ctxs, states
end

# S1adjS1 now lives in Constructions (exported from there).

"Datum of the effective flow in Theorem prop:rH: 𝒢^{1/2}φ₀ = (P + ½δ²S₁*S₁)φ₀ + O(δ³)."
lowdin_datum(M::ReducedModel, ℓ, φ₀, δ) = (u = M.P(ℓ, φ₀); u .+ (δ^2/2) .* S1adjS1(M, ℓ, u))

"""
Field of Theorem prop:rH at p = 2: e^{-iE_ℓT/δ}(P+δS₁+δ²S₂)𝒢^{-1/2} w, 𝒢^{-1/2} = P - ½δ²S₁*S₁ + O(δ³),
for w = e^{-iTℍ̃}𝒢^{1/2}φ₀ (terms of order δ³ dropped).
"""
lowdin_field(M::ReducedModel, ℓ, w, T, δ) =
  cis(-M.E[ℓ]*T/δ) .* (slaving(M, ℓ, w, δ) .- (δ^2/2) .* S1adjS1(M, ℓ, w))

"‖∂_X U‖/‖U‖ for the rows `rows` of an n-component periodic field U sampled on [-L, L) (spectral)."
function h1_ratio(U::AbstractVector, n::Int, rows, L::Real)
  F = fft(reshape(U, n, :)[rows, :], 2)
  k = (π/L) .* fftfreq(size(F, 2), size(F, 2))
  return sqrt(sum(abs2.(F) .* transpose(k.^2)) / sum(abs2, F))
end

"exp(-itH)ψ₀ at the increasing times ts, by Lanczos in substeps of length ≤ dtmax."
function evolve_long(H::AbstractMatrix, ψ₀::AbstractVector, ts::AbstractVector; dtmax=20.0, tol=1e-12)
  out = Vector{Vector{ComplexF64}}(undef, length(ts))
  ψ, tprev = ComplexF64.(ψ₀), 0.0
  for (i, t) in enumerate(ts)
    t ≥ tprev || throw(ArgumentError("times must be nonnegative and increasing"))
    m = ceil(Int, (t - tprev) / dtmax)
    for _ in 1:m
      ψ, info = exponentiate(H, -im * (t - tprev) / m, ψ; ishermitian=true, tol=tol)
      info.converged ≥ 1 || error("Lanczos substep did not converge: $info")
    end
    out[i], tprev = copy(ψ), t
  end
  return out
end

end
