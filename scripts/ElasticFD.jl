module ElasticFD

using LinearAlgebra
using StaticArrays
using Unitful

using AtomsCalculators

import ..HCPUtils: EV_A3_TO_GPA, make_hcp_unit_cell

export apply_x_uniaxial,
       apply_y_uniaxial,
       apply_xz_shear,
       apply_xy_shear,
       apply_xy_orthorhombic,
       stress_curve,
       fit_slope,
       fd_constant_GPa

# -----------------------
# Deformations
# -----------------------

function apply_x_uniaxial(cell_vectors, δ)
    F = @SMatrix [1.0+δ 0.0 0.0;
                  0.0   1.0 0.0;
                  0.0   0.0 1.0]
    return Tuple(SVector{3}(F * v) for v in cell_vectors)
end

function apply_z_uniaxial(cell_vectors, δ)
    F = @SMatrix [1.0 0.0 0.0;
                  0.0 1.0 0.0;
                  0.0 0.0 1.0+δ]
    return Tuple(SVector{3}(F * v) for v in cell_vectors)
end

function apply_y_uniaxial(cell_vectors, δ)
    F = @SMatrix [1.0 0.0 0.0;
                  0.0 1.0+δ 0.0;
                  0.0 0.0 1.0]
    return Tuple(SVector{3}(F * v) for v in cell_vectors)
end

"""
Engineering shear γ = δ in xz:
x' = x + δ z  (using F[1,3] = δ)
"""
function apply_xz_shear(cell_vectors, δ)
    F = @SMatrix [1.0 0.0 δ;
                  0.0 1.0 0.0;
                  0.0 0.0 1.0]
    return Tuple(SVector{3}(F * v) for v in cell_vectors)
end

"""
Engineering shear γ = δ in xy:
x' = x + δ y  (using F[1,2] = δ)
"""
function apply_xy_shear(cell_vectors, δ)
    F = @SMatrix [1.0 δ 0.0;
                  0.0 1.0 0.0;
                  0.0 0.0 1.0]
    return Tuple(SVector{3}(F * v) for v in cell_vectors)
end

"""
Orthorhombic xy:
x scaled by (1+δ), y scaled by (1-δ) (often yields C11-C12 from σxx vs δ)
"""
function apply_xy_orthorhombic(cell_vectors, δ)
    F = @SMatrix [1.0+δ 0.0 0.0;
                  0.0 1.0-δ 0.0;
                  0.0 0.0 1.0]
    return Tuple(SVector{3}(F * v) for v in cell_vectors)
end

# -----------------------
# Stress sampling
# -----------------------

"""
    stress_curve(model, d, deformation; cell_vectors_unitful, element=:Zn)

Compute stress tensor S(δ) = virial/V for each δ.
Returns Vector of 3×3 matrices (Unitful quantities).
"""
function stress_curve(model, d, deformation; cell_vectors_unitful, element::Symbol=:Zn)
    Ss = Vector{Any}(undef, length(d))
    for (n, δ) in enumerate(d)
        strained = deformation(cell_vectors_unitful, δ)
        sys = make_hcp_unit_cell(strained; element=element)
        V = dot(sys.cell.cell_vectors[1], cross(sys.cell.cell_vectors[2], sys.cell.cell_vectors[3]))
        Ss[n] = AtomsCalculators.virial(sys, model) ./ V
    end
    return Ss
end

# -----------------------
# Fitting helpers
# -----------------------

"""
    fit_slope(d::Vector{Float64}, y::Vector{Float64}; degree=1)

OLS polynomial fit. Returns slope coefficient of d^1 term.
If degree=1, slope is coeffs[2].
"""
function fit_slope(d::Vector{Float64}, y::Vector{Float64}; degree::Int=1)
    n = length(d)
    X = zeros(n, degree+1)
    for k in 0:degree
        X[:, k+1] .= d.^k
    end
    coeffs = X \ y
    return coeffs[2], coeffs
end

"""
    fd_constant_GPa(model, d, deformation, component;
                    cell_vectors_unitful, sign=-1.0, degree=1)

Compute elastic constant from slope of stress component vs δ.

- component is (i,j) tuple (e.g. (1,1) or (1,3))
- sign lets you match your convention (you often used -S[i,j])
"""
function fd_constant_GPa(model, d, deformation, component::Tuple{Int,Int};
                         cell_vectors_unitful,
                         element::Symbol=:Zn,
                         sign::Float64=-1.0,
                         degree::Int=1)
    Ss = stress_curve(model, d, deformation; cell_vectors_unitful=cell_vectors_unitful, element=element)
    i,j = component
    y = [sign * ustrip(S[i,j]) for S in Ss]  # numeric in eV/Å^3
    slope, _ = fit_slope(Vector{Float64}(d), Vector{Float64}(y); degree=degree)
    return EV_A3_TO_GPA * slope
end

end # module
