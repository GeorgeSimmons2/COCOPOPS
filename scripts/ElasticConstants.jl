module ElasticConstants

using LinearAlgebra
using StaticArrays
using ForwardDiff

export C_ij, poly_D2A, poly_elastic_operators

function C_ij(φ, neighbour_vectors, cell_vectors_unitless; natoms=2)
    
    V0 = dot(cell_vectors_unitless[1], cross(cell_vectors_unitless[2], cell_vectors_unitless[3])) ./ 2

    φ1(r) = ForwardDiff.derivative(φ, r)
    φ1_r(r) = φ1(r) / r
    D2φ(r) = ForwardDiff.derivative(φ1_r, r) / r

    C11 = 0.
    C12 = 0.
    C13 = 0.
    C33 = 0.
    C44 = 0.

    for r in neighbour_vectors
        rmag = norm(r)
        D2φ_cur = D2φ(rmag)
        C11 += r[1] ^ 4 * D2φ_cur
        C12 += r[1] ^ 2 * r[2] ^ 2 * D2φ_cur
        C13 += r[1] ^ 2 * r[3] ^ 2 * D2φ_cur
        C33 += r[3] ^ 4 * D2φ_cur
        C44 += r[2] ^ 2 * r[3] ^ 2 * D2φ_cur
    end

    C11 *= 1. / (2. * V0) * 160.2176621
    C12 *= 1. / (2. * V0) * 160.2176621
    C13 *= 1. / (2. * V0) * 160.2176621
    C33 *= 1. / (2. * V0) * 160.2176621
    C44 *= 1. / (2. * V0) * 160.2176621
    C66  = (1. / 2.) * (C11 - C12)
    return C11, C12, C13, C33, C44, C66
end

function poly_D2A(r::Real, N::Int)
    B = zeros(Float64, N+1)
    # n=0 => 0
    for n in 1:N
        # D^2 r^n = n*(n-2)*r^(n-4)
        B[n+1] = n * (n - 2) * r^(n - 4)
    end
    return B
end

function poly_elastic_operators(N::Int, neighbour_vectors, cell_vectors_unitless; natoms::Int=2)
    V0 = dot(cell_vectors_unitless[1], cross(cell_vectors_unitless[2], cell_vectors_unitless[3])) / natoms
    pref = (160.2176621) / (2.0 * V0)

    L11 = zeros(Float64, N+1)
    L12 = zeros(Float64, N+1)
    L13 = zeros(Float64, N+1)
    L33 = zeros(Float64, N+1)
    L44 = zeros(Float64, N+1)

    for rvec in neighbour_vectors
        x, y, z = rvec
        r = norm(rvec)
        B = poly_D2A(r, N)  # row vector length N+1

        L11 .+= (x^4)       .* B
        L12 .+= (x^2*y^2)   .* B
        L13 .+= (x^2*z^2)   .* B
        L33 .+= (z^4)       .* B
        L44 .+= (y^2*z^2)   .* B
    end

    # apply prefactor
    L11 .*= pref
    L12 .*= pref
    L13 .*= pref
    L33 .*= pref
    L44 .*= pref

    return L11, L12, L13, L33, L44
end
end