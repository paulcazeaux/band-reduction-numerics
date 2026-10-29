module Constructions
# Model-agnostic constructions of Section 2 on any macroscopic discretization:
#   C1 (thm:main_higher_order): the order-p hierarchy eq:def_phout–eq:def_phin, prescribed data;
#   C2 (def:single): the same hierarchy with band-adapted data (no redistribution, φ_in^j(0) = 0);
#   C3 (Sec. 2.3): the resummed effective Hamiltonian H_{0ℓ} + δ𝒦^{(1)}_ℓ for the data-carrying
#      sector ℓ, with the slaving map u = (P_ℓ + δS₁ + δ²S₂)w of Definition def:S.
# A model is a set of closures on flat field vectors (components fastest):
#   H(i, u) = Op^w(b_i) u,   P(ℓ, u) = P_ℓ u,   ash(ℓ, u) = a♯_ℓ u   (P_ℓ, a♯_ℓ act pointwise),
# and the distinct eigenvalues E_ℓ of a⁰. Every quantity of the hierarchy is linear in the state,
# so D_T Q(Y) = Q(D_T Y) with D_T Y = -i∂_T Y = -gen(Y), as in Kekule.jl.

using LinearAlgebra, KrylovKit

export ReducedModel, hierarchy_states, hierarchy_field, K0, K1, S1, S2, slaving,
       resummed_generator, resummed_states, resummed_field, K2, S3, slaving3, resummed2_states, resummed2_field,
       S1adjS1, S1adj, S2adj, rH2, rH_generator, Gcorr, rH_datum, rH_field, hermitian_flow, cutoff_model,
       Sop, allsector_datum

struct ReducedModel
  H::Function      # (i, u) -> Op^w(b_i) u
  P::Function      # (ℓ, u) -> P_ℓ u
  ash::Function    # (ℓ, u) -> a♯_ℓ u
  E::Vector{Float64}
end

########################################
# C1, C2: the order-p hierarchy        #
########################################

# Per-sector state Y_ℓ = (φ⁰_ℓ, φ_in^{1,ℓ}, …, φ_in^{p-1,ℓ}); sectors are coupled only through
# the initial data, so each is evolved separately.
struct Ctx
  M::ReducedModel
  ℓ::Int
  n::Int
  p::Int
end
comp(c::Ctx, Y, j) = view(Y, j*c.n+1:(j+1)*c.n)

"φ^j_ℓ(Y) for 0 ≤ j ≤ p-1: j = 0 is the state component, j ≥ 1 is φ_in^j + φ_out^j."
phi(c::Ctx, Y, j) = j == 0 ? Vector(comp(c, Y, 0)) : comp(c, Y, j) .+ phout(c, Y, j)

"eq:def_phout: φ_out^{j,ℓ} = -a♯_ℓ (D_T φ^{j-1}_ℓ + Σ_{i<j} H_i φ^{j-1-i}_ℓ), 1 ≤ j ≤ p."
function phout(c::Ctx, Y, j)
  dY = -gen(c, Y, j - 1)
  s = phi(c, dY, j - 1)
  for i in 0:j-1
    s .+= c.M.H(i, phi(c, Y, j - 1 - i))
  end
  return -c.M.ash(c.ℓ, s)
end

"i∂_T Y for the stages ≤ upto (eq:def_phin): i∂_T φ_in^j = H_{0ℓ}φ_in^j + P_ℓ(H₀φ_out^j + Σ_{1≤i≤j} H_iφ^{j-i})."
function gen(c::Ctx, Y, upto=c.p - 1)
  out = zeros(ComplexF64, length(Y))
  P(u) = c.M.P(c.ℓ, u)
  for j in 0:upto
    x = P(c.M.H(0, P(Vector(comp(c, Y, j)))))
    if j ≥ 1
      s = c.M.H(0, phout(c, Y, j))
      for i in 1:j
        s .+= c.M.H(i, phi(c, Y, j - i))
      end
      x .+= P(s)
    end
    comp(c, out, j) .= x
  end
  return out
end

"""
Order-p construction with data φ₀ at the increasing slow times Ts (starting at 0). Returns the
contexts and, for each sector, the states at each time. `adapted = false`: prescribed data, with
the redistribution φ_in^{j,ℓ}(0) = -P_ℓ Σ_ℓ' φ_out^{j,ℓ'}(0) (eq:def_phin); `adapted = true`:
band-adapted data (def:single), φ_in^{j,ℓ}(0) = 0.
"""
function hierarchy_states(M::ReducedModel, φ₀::AbstractVector, Ts::AbstractVector; p::Int,
                          adapted::Bool=false, tol=1e-11, krylovdim=40)
  n, L = length(φ₀), length(M.E)
  ctxs = [Ctx(M, ℓ, n, p) for ℓ in 1:L]
  Y0 = [vcat(M.P(ℓ, ComplexF64.(φ₀)), zeros(ComplexF64, (p - 1)*n)) for ℓ in 1:L]
  if !adapted
    for j in 1:p-1
      tot = sum(phout(ctxs[ℓ′], Y0[ℓ′], j) for ℓ′ in 1:L)
      for ℓ in 1:L
        comp(ctxs[ℓ], Y0[ℓ], j) .= -M.P(ℓ, tot)
      end
    end
  end
  states = map(1:L) do ℓ
    us = Vector{Vector{ComplexF64}}(undef, length(Ts))
    Y, Tprev = Y0[ℓ], 0.0
    for (k, T) in enumerate(Ts)
      T ≥ Tprev || throw(ArgumentError("times must be nonnegative and increasing"))
      if T > Tprev && norm(Y) > 0
        Y, info = exponentiate(y -> gen(ctxs[ℓ], y), -im*(T - Tprev), Y; tol=tol, krylovdim=krylovdim)
        info.converged ≥ 1 || @warn "Krylov exponentiation did not converge" info
      end
      us[k], Tprev = copy(Y), T
    end
    us
  end
  return ctxs, states
end

"""
U(T) = Σ_ℓ e^{-iE_ℓT/δ} φ_ℓ(T) for the construction of order q ≤ p (states from a p-run):
φ_ℓ = φ⁰ + Σ_{j=1}^q δ^j (φ_out^j + [j < q] φ_in^j). The hierarchy is triangular, so the
lower-order constructions are exactly the truncations of the p-run.
"""
function hierarchy_field(ctxs, states, k::Int, T::Real, δ::Real, q::Int)
  q ≤ ctxs[1].p || throw(ArgumentError("order $q exceeds the order of the run ($(ctxs[1].p))"))
  U = zeros(ComplexF64, ctxs[1].n)
  for (c, st) in zip(ctxs, states)
    Y = st[k]
    norm(Y) == 0 && continue
    φ = Vector(comp(c, Y, 0))
    for j in 1:q
      φ .+= δ^j .* phout(c, Y, j)
      j < q && (φ .+= δ^j .* comp(c, Y, j))
    end
    U .+= cis(-c.M.E[c.ℓ] * T/δ) .* φ
  end
  return U
end

########################################
# C3: resummed effective Hamiltonian   #
########################################

# Slaving map and effective Hamiltonian from Definition def:S (b_j may vanish for j ≥ 1);
# inputs u are fields in Ran P_ℓ.
"𝒦^{(0)}_ℓ = H_{0ℓ} = P_ℓ H₀ P_ℓ."
K0(M::ReducedModel, ℓ, u) = M.P(ℓ, M.H(0, M.P(ℓ, u)))
"S₁ = -a♯_ℓ H₀ P_ℓ."
S1(M::ReducedModel, ℓ, u) = -M.ash(ℓ, M.H(0, u))
"𝒦^{(1)}_ℓ = P_ℓ H₁ P_ℓ + P_ℓ H₀ S₁ = P_ℓ H₁ P_ℓ + Σ_ℓ."
K1(M::ReducedModel, ℓ, u) = M.P(ℓ, M.H(1, u) .+ M.H(0, S1(M, ℓ, u)))
"S₂ = -a♯_ℓ (H₀S₁ + H₁P_ℓ - S₁𝒦^{(0)})."
S2(M::ReducedModel, ℓ, u) = -M.ash(ℓ, M.H(0, S1(M, ℓ, u)) .+ M.H(1, u) .- S1(M, ℓ, K0(M, ℓ, u)))

"u = (P_ℓ + δS₁ + δ²S₂) w: the dressed (band-adapted, p = 2) datum for w = φ₀, and the C3 reconstruction."
slaving(M::ReducedModel, ℓ, w, δ) = (w = M.P(ℓ, w); w .+ δ .* S1(M, ℓ, w) .+ δ^2 .* S2(M, ℓ, w))

"The resummed generator H_{0ℓ} + δ𝒦^{(1)}_ℓ (Hermitian), as a closure."
resummed_generator(M::ReducedModel, ℓ, δ) = u -> K0(M, ℓ, u) .+ δ .* K1(M, ℓ, M.P(ℓ, u))

"w(T) = exp(-iT(H_{0ℓ} + δ𝒦^{(1)}_ℓ)) w₀ at the increasing slow times Ts (Lanczos)."
function resummed_states(M::ReducedModel, ℓ, w₀::AbstractVector, Ts::AbstractVector, δ::Real; tol=1e-11, krylovdim=40)
  A = resummed_generator(M, ℓ, δ)
  us = Vector{Vector{ComplexF64}}(undef, length(Ts))
  w, Tprev = M.P(ℓ, ComplexF64.(w₀)), 0.0
  for (k, T) in enumerate(Ts)
    T ≥ Tprev || throw(ArgumentError("times must be nonnegative and increasing"))
    if T > Tprev
      w, info = exponentiate(A, -im*(T - Tprev), w; ishermitian=true, tol=tol, krylovdim=krylovdim)
      info.converged ≥ 1 || @warn "Krylov exponentiation did not converge" info
    end
    us[k], Tprev = copy(w), T
  end
  return us
end

"C3 field e^{-iE_ℓT/δ}(P_ℓ + δS₁ + δ²S₂) w(T), including the fast phase."
resummed_field(M::ReducedModel, ℓ, w, T::Real, δ::Real) = cis(-M.E[ℓ]*T/δ) .* slaving(M, ℓ, w, δ)

# Second-order resummation (Definition def:S one step further), Schur form: the generator
# H_{0ℓ} + δ𝒦^{(1)} + δ²𝒦^{(2)} is not Hermitian (Q_ℓ) but similar to a Hermitian
# one up to higher order; it is propagated with Arnoldi. Reconstruction with S up to S₃.
"𝒦^{(2)}_ℓ = P_ℓ(H₀S₂ + H₁S₁ + H₂P_ℓ)."
K2(M::ReducedModel, ℓ, u) = M.P(ℓ, M.H(0, S2(M, ℓ, u)) .+ M.H(1, S1(M, ℓ, u)) .+ M.H(2, u))
"S₃ = -a♯_ℓ (H₀S₂ + H₁S₁ + H₂P_ℓ - S₂𝒦^{(0)} - S₁𝒦^{(1)})."
S3(M::ReducedModel, ℓ, u) = -M.ash(ℓ, M.H(0, S2(M, ℓ, u)) .+ M.H(1, S1(M, ℓ, u)) .+ M.H(2, u) .-
                                      S2(M, ℓ, K0(M, ℓ, u)) .- S1(M, ℓ, K1(M, ℓ, u)))
slaving3(M::ReducedModel, ℓ, w, δ) = (w = M.P(ℓ, w); w .+ δ .* S1(M, ℓ, w) .+ δ^2 .* S2(M, ℓ, w) .+ δ^3 .* S3(M, ℓ, w))

"w(T) = exp(-iT(H_{0ℓ} + δ𝒦^{(1)} + δ²𝒦^{(2)})) w₀ (Schur form, Arnoldi)."
function resummed2_states(M::ReducedModel, ℓ, w₀::AbstractVector, Ts::AbstractVector, δ::Real; tol=1e-11, krylovdim=40)
  A(u) = (v = M.P(ℓ, u); K0(M, ℓ, v) .+ δ .* K1(M, ℓ, v) .+ δ^2 .* K2(M, ℓ, v))
  us = Vector{Vector{ComplexF64}}(undef, length(Ts))
  w, Tprev = M.P(ℓ, ComplexF64.(w₀)), 0.0
  for (k, T) in enumerate(Ts)
    if T > Tprev
      w, info = exponentiate(A, -im*(T - Tprev), w; tol=tol, krylovdim=krylovdim)
      info.converged ≥ 1 || @warn "Krylov exponentiation did not converge" info
    end
    us[k], Tprev = copy(w), T
  end
  return us
end

resummed2_field(M::ReducedModel, ℓ, w, T::Real, δ::Real) = cis(-M.E[ℓ]*T/δ) .* slaving3(M, ℓ, w, δ)

#############################################################
# Theorem prop:rH, Corollary cor:rH_eps                   #
#############################################################
# Hermitian effective Hamiltonian ℍ of eq:def_rH through its coefficients (Remark rem:rH_expansion)
# ℍ₀ = K0, ℍ₁ = K1, ℍ₂ = rH2, and the construction of Theorem prop:rH,
#   ψ = (P+S)𝒢^{-1/2} e^{-iTℍ̃} 𝒢^{1/2} φ₀,   ℍ̃ = Σ_{j<p} δ^j ℍ_j,   S = Σ_{j≤p} δ^j S_j,
# for p = 2, 3, with 𝒢 = P + S*S and 𝒢^{±1/2} expanded to order δ^p. The S_j of Definition def:S
# coincide with those above (Lemma lem:Pi_S). ℍ₂ = K2 − ½[K0, S₁*S₁] (K2 is its Schur form).
# Optional frequency cutoff: `cutoff_model`; data in all sectors: `allsector_datum`.

"S₁*S₁ u = P_ℓ H₀ a♯_ℓ a♯_ℓ H₀ P_ℓ u (S₁ = -a♯_ℓ H₀ P_ℓ, a♯_ℓ and H₀ self-adjoint)."
S1adjS1(M::ReducedModel, ℓ, u) = M.P(ℓ, M.H(0, M.ash(ℓ, M.ash(ℓ, M.H(0, M.P(ℓ, u))))))
"S₁* v = -P_ℓ H₀ a♯_ℓ v."
S1adj(M::ReducedModel, ℓ, v) = -M.P(ℓ, M.H(0, M.ash(ℓ, v)))
"S₂* v = -(S₁*H₀ + P_ℓH₁ - 𝒦^{(0)}S₁*) a♯_ℓ v, the adjoint of S₂ = -a♯_ℓ(H₀S₁ + H₁P_ℓ - S₁𝒦^{(0)})."
S2adj(M::ReducedModel, ℓ, v) = (a = M.ash(ℓ, v);
  -(S1adj(M, ℓ, M.H(0, a)) .+ M.P(ℓ, M.H(1, a)) .- K0(M, ℓ, S1adj(M, ℓ, a))))

"""
ℍ₂ of Remark rem:rH_expansion: P𝐇₂P − 2Re(P𝐇₁a♯𝐇₀P) + P𝐇₀a♯𝐇₀a♯𝐇₀P − Re(P𝐇₀P𝐇₀(a♯)²𝐇₀P),
with Re X = (X + X*)/2 (all factors self-adjoint).
"""
function rH2(M::ReducedModel, ℓ, u)
  u = M.P(ℓ, u)
  PH(i, v) = M.P(ℓ, M.H(i, v))
  a(v) = M.ash(ℓ, v)
  t = PH(2, u)
  t .-= PH(1, a(M.H(0, u))) .+ PH(0, a(M.H(1, u)))
  t .+= PH(0, a(M.H(0, a(M.H(0, u)))))
  t .-= (K0(M, ℓ, S1adjS1(M, ℓ, u)) .+ S1adjS1(M, ℓ, K0(M, ℓ, u))) ./ 2
  return t
end

"ℍ̃ = Σ_{j<p} δ^j ℍ_j (p = 2, 3) as a closure on Ran P_ℓ; ℍ₀ = H_{0ℓ} from M0 (uncut, as in eq:def_rH)."
rH_generator(M::ReducedModel, ℓ, δ; p::Int=2, M0::ReducedModel=M) = function (u)
  v = M.P(ℓ, u)
  w = K0(M0, ℓ, v) .+ δ .* K1(M, ℓ, v)
  p ≥ 3 && (w .+= δ^2 .* rH2(M, ℓ, v))
  return w
end

"(𝒢 − P)u to order δ^p (p = 2, 3): δ²S₁*S₁u + δ³(S₁*S₂ + S₂*S₁)u."
function Gcorr(M::ReducedModel, ℓ, u, δ, p::Int)
  u = M.P(ℓ, u)
  c = δ^2 .* S1adjS1(M, ℓ, u)
  p ≥ 3 && (c .+= δ^3 .* (S1adj(M, ℓ, S2(M, ℓ, u)) .+ S2adj(M, ℓ, S1(M, ℓ, u))))
  return c
end

"Datum of the effective flow, 𝒢^{1/2}P_ℓφ₀ = (P + ½(𝒢 − P))φ₀ to order δ^p."
rH_datum(M::ReducedModel, ℓ, φ₀, δ; p::Int=2) = (u = M.P(ℓ, φ₀); u .+ Gcorr(M, ℓ, u, δ, p) ./ 2)

"""
Field of Theorem prop:rH: e^{-iE_ℓT/δ}(P + S)𝒢^{-1/2} w, expanded to order δ^p (p = 2, 3), for
w = e^{-iTℍ̃}𝒢^{1/2}φ₀.
"""
function rH_field(M::ReducedModel, ℓ, w, T::Real, δ::Real; p::Int=2)
  w = M.P(ℓ, w)
  A = S1adjS1(M, ℓ, w)
  u = w .+ δ .* S1(M, ℓ, w) .+ δ^2 .* (S2(M, ℓ, w) .- A ./ 2)
  if p ≥ 3
    B = S1adj(M, ℓ, S2(M, ℓ, w)) .+ S2adj(M, ℓ, S1(M, ℓ, w))
    u .+= δ^3 .* (S3(M, ℓ, w) .- B ./ 2 .- S1(M, ℓ, A) ./ 2)
  end
  return cis(-M.E[ℓ]*T/δ) .* u
end

"w(T) = exp(-iTA)w₀ at the increasing slow times Ts, for a Hermitian generator A (Lanczos)."
function hermitian_flow(A::Function, w₀::AbstractVector, Ts::AbstractVector; tol=1e-11, krylovdim=40)
  us = Vector{Vector{ComplexF64}}(undef, length(Ts))
  w, Tprev = ComplexF64.(w₀), 0.0
  for (k, T) in enumerate(Ts)
    T ≥ Tprev || throw(ArgumentError("times must be nonnegative and increasing"))
    if T > Tprev && norm(w) > 0
      w, info = exponentiate(A, -im*(T - Tprev), w; ishermitian=true, tol=tol, krylovdim=krylovdim)
      info.converged ≥ 1 || @warn "Krylov exponentiation did not converge" info
    end
    us[k], Tprev = copy(w), T
  end
  return us
end

"""
Frequency-truncated model of Section 2.3: H^ε(i, u) = χ_ε b_i χ_ε u, where `χε` applies the real
Fourier multiplier χ(εζ) to a field (it commutes with the pointwise P_ℓ, a♯_ℓ).
"""
cutoff_model(M::ReducedModel, χε::Function) = ReducedModel((i, u) -> χε(M.H(i, χε(u))), M.P, M.ash, M.E)

"S^ℓ u = Σ_{j≤p} δ^j S_j P_ℓ u (p = 2, 3)."
function Sop(M::ReducedModel, ℓ, u, δ, p::Int)
  u = M.P(ℓ, u)
  s = δ .* S1(M, ℓ, u) .+ δ^2 .* S2(M, ℓ, u)
  p ≥ 3 && (s .+= δ^3 .* S3(M, ℓ, u))
  return s
end

"""
Data in all sectors (remark following Theorem prop:rH): u = (I + Σ_ℓ S^ℓ)⁻¹φ₀ by Neumann
iteration (Σ_ℓ S^ℓ = O(δ), so p iterations are exact to O(δ^{p+1})). Then Σ_ℓ (P_ℓ + S^ℓ)P_ℓu = φ₀
to that order, and each sector ℓ is evolved from rH_datum(M, ℓ, u, δ; p) with its own ℍ̃^ℓ.
"""
function allsector_datum(M::ReducedModel, φ₀::AbstractVector, δ; p::Int=2)
  u = ComplexF64.(φ₀)
  for _ in 1:p
    u = φ₀ .- sum(Sop(M, ℓ, u, δ, p) for ℓ in eachindex(M.E))
  end
  return u
end

end
