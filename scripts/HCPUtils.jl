module HCPUtils

using LinearAlgebra
using StaticArrays
using Unitful

using AtomsBase
using AtomsBuilder
using AtomsCalculators
using GeometryOptimization

export EV_A3_TO_GPA,
       hcp_cell_vectors,
       hcp_basis_cart,
       make_hcp_unit_cell,
       cell_volume,
       per_atom_volume,
       relaxed_cell_vectors,
       relax_cell!,
       neighbor_vectors

const EV_A3_TO_GPA = 160.2176621  # eV/Å^3 -> GPa

"""
    hcp_cell_vectors(a, c; rotated=true)

Return cell vectors as SVector{3,Float64} (unitless).
If rotated=true, uses your convenient rotated basis.
"""
function hcp_cell_vectors(a::Real, c::Real; rotated::Bool=true)
    if rotated
        return (
            SVector(0.5, -sqrt(3)/2, 0.0) .* a,
            SVector(0.5,  sqrt(3)/2, 0.0) .* a,
            SVector(0.0,  0.0,       1.0) .* c
        )
    else
        return (
            SVector(a, 0.0, 0.0),
            SVector(-a/2, sqrt(3)*a/2, 0.0),
            SVector(0.0, 0.0, c)
        )
    end
end

"""
    hcp_basis_cart(cell_vectors)

Two-atom HCP basis in Cartesian coords (unitless):
(0,0,0) and (2/3)a1 + (1/3)a2 + (1/2)a3
"""
function hcp_basis_cart(cell_vectors)
    a1,a2,a3 = cell_vectors
    return (
        SVector(0.0,0.0,0.0),
        (2/3)*a1 + (1/3)*a2 + 0.5*a3
    )
end

cell_volume(cell_vectors) = dot(cell_vectors[1], cross(cell_vectors[2], cell_vectors[3]))
per_atom_volume(cell_vectors; natoms::Int=2) = cell_volume(cell_vectors) / natoms

"""
    make_hcp_unit_cell(cell_vectors_with_units; element=:Zn)

Build a periodic 2-atom HCP unit cell from lattice vectors (with units).
"""
function make_hcp_unit_cell(cell_vectors_with_units; element::Symbol=:Zn)
    a1,a2,a3 = cell_vectors_with_units

    frac_basis = (
        SVector(0.0, 0.0, 0.0),
        SVector(2/3, 1/3, 1/2),
    )

    cart = [a1*f[1] + a2*f[2] + a3*f[3] for f in frac_basis]
    atoms = [Atom(element, pos) for pos in cart]
    return periodic_system(atoms, (a1,a2,a3); pbc=(true,true,true))
end

"""
    relax_cell!(cell_vectors_with_units, model; element=:Zn, tol_virial=1e-9u"Å")

Relax the unit cell with variable cell using the *given model*.
Returns (relaxed_system, results).
"""
function relax_cell!(cell_vectors_with_units, model;
                     element::Symbol=:Zn,
                     tol_virial=1e-6u"Å")
    sys0 = make_hcp_unit_cell(cell_vectors_with_units)
    results = GeometryOptimization.minimize_energy!(sys0, model; variablecell=true, tol_virial=tol_virial)
    return results.system, results
end

"""
    relaxed_cell_vectors(system)

Return relaxed cell vectors as:
- unitless Float64 SVectors (Å stripped)
- unitful vectors (as stored in system)
"""
function relaxed_cell_vectors(system)
    v = system.cell.cell_vectors
    v_unitful = (v[1], v[2], v[3])
    v_unitless = (SVector{3,Float64}(ustrip.(v[1])),
                  SVector{3,Float64}(ustrip.(v[2])),
                  SVector{3,Float64}(ustrip.(v[3])))
    return v_unitless, v_unitful
end

"""
    neighbor_vectors(cell_vectors_unitless, basis_unitless; rcut=3.0, nmax=3)

Generate displacement vectors r (unitless Å) from origin atom (basis[1]) to all images/basis atoms.
Returns all r with 0 < |r| ≤ rcut.
"""
function neighbor_vectors(cell_vectors_unitless, basis_unitless; rcut::Real=3.0, nmax::Int=3)
    a1,a2,a3 = cell_vectors_unitless
    rlist = SVector{3,Float64}[]
    for i in -nmax:nmax, j in -nmax:nmax, k in -nmax:nmax
        T = i*a1 + j*a2 + k*a3
        for b in basis_unitless
            r = T + b
            rmag = norm(r)
            if rmag > 1e-10 && rmag <= rcut
                push!(rlist, SVector{3,Float64}(r))
            end
        end
    end
    sort!(rlist, by=norm)
    return rlist
end

end # module
