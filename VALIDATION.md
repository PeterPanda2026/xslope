# Validation of the built-in mesher

This copy of xslope replaces the external gmsh mesher with `xslope/meshgen.py`.
The checks below compare the new meshes, and the analyses run on them, with the
original gmsh-based version. "Locked" values are the original project's own
results, which were computed on gmsh meshes.

## Mesh checks (xslope's own test scripts)

Passed on the new mesher:

| Check | What it covers |
|---|---|
| `meshgen_check` (new, in this repository) | Exact zone areas, conformity, no inverted elements, reinforcement lines on element edges, refinement, structured grids, determinism, for tri3/tri6/quad4/quad8/quad9 |
| `quad_mesh_check` | Quadrilateral quality on seven corpus sections, structured sweeps, boundary spacing, size at refined features, determinism |
| `bonded_junction_check`, `reinforce_mesh_geometry_check`, `reinforce_in_ground_check` | Reinforcement and pile lines on element edges, shared nodes where lines meet |
| `joint_junction_check`, `joint_network_check` | Joint (slip) elements split along the lines; closed-form checks through junctions |
| `refine_thin_zones_check` | Thin-zone refinement |
| `pile_symmetry_check`, `pile_capacity_check`, `beam_element_check` | Pile elements |
| `flow_recovery_check` | Gradient and Darcy velocity reproduce a linear field exactly on all element types |
| `audit_engine_check` | Engine audit, including meshed models |
| `joint_element_check` | Interface elements against closed-form results: direct shear, block on a plane, pullout, infinite slope, residual strength, dilation |
| `pile_hinge_end_check`, `elastic_base_check`, `face_load_check`, `fem_guards_check` | Pile end conditions, elastic foundations, face loads, FEM input guards |

Also failing on the original gmsh version on the same computer, so not caused by
the mesher: `fem_1d_details_check` (a locked last-digit value), `joint_surfaces_check`
(needs the PySide6 desktop library) and `joint_mesh_check` leg i.

Expected to differ: checks that compare against gmsh's exact element counts or
stored gmsh mesh files (`joint_mesh_check` leg i, `joint_end_snap_check`, the
`mesh_elements` locks). A different mesher gives different counts.

On ten verification models the new meshes have 0.80-1.06 times gmsh's element
count, with similar shape quality (the same worst angles, which the geometry
sets, and a comparable 1st-percentile angle).

## Steady seepage (57 regression rows)

Every flow rate and head is within the row's tolerance. The largest differences
from the locked values are 1.4 % in flow rate and under 0.1 % in head. Rows still
reported as failing do so only on the suite's additional "as printed" check,
which requires the last printed digit (taken from a gmsh mesh) to be reproduced.

## FEM strength reduction (factor of safety)

Full strength-reduction searches on the new meshes, against the locked values:

| Row | Element | Locked (gmsh) | New mesher | Difference |
|---|---|---|---|---|
| FEM-1 embankment | tri6 | 1.3711 | 1.3867 | +1.1 % |
| Griffiths & Lane example 1 (published 1.4) | tri6 | 1.395 | 1.4023 | +0.5 % |
| FEM-3 jointed liner | tri6 | 1.285 | 1.2852 | +0.0 % |
| FEM-2 reinforced slope | tri6 | 1.535 | 1.5117 | -1.5 % |
| FEM-4 pile wall | tri6 | 1.730 | 1.7383 | +0.5 % |
| Griffiths, locking demonstration | quad4 | 1.738 | 1.7930 | +3.2 % |
| Griffiths | quad9 | 1.402 | 1.4258 | +1.7 % |
| Griffiths, locking demonstration | tri3 | 1.762 | 1.7539 | -0.5 % |
| Griffiths 6, full water | tri6 | 1.867 | 1.8672 | +0.0 % |
| VP106 free mesh | tri6 | 1.578 | 1.5781 | +0.0 % |
| Multiple layers | quad8 | 1.132 | 1.1324 | +0.0 % |
| Torggler 3b, plate | tri6 | 1.743 | 1.7430 | +0.0 % |
| FEM-3 block wall, grid | tri6 | 1.5156 | 1.5391 | +1.5 % |
| FEM-4 piles | tri6 | 1.363 | 1.3633 | +0.0 % |
| FEM-5 rock joints, slab | tri6 | 1.199 | 1.1992 | +0.0 % |
| Griffiths | quad8 | 1.379 | 1.3867 | +0.6 % |
| Griffiths example 2 | quad8 | 1.347 | 1.3469 | -0.0 % |
| Hoek-Brown slope | tri6 | 1.166 | 1.1656 | -0.0 % |
| COMBO-1 | tri6 | 1.262 | 1.2695 | +0.6 % |
| Non-circular slope | tri6 | 1.591 | at least 1.5875 | see note |

Apart from the quad4 locking demonstration (+3.2 %), every row is within 1.7 %
of the locked value; 14 of the 19 rows with a single value are within the
suite's 0.01 tolerance. On the non-circular slope the search returned only a
lower bound (FS of at least 1.5875); the locked 1.591 lies above it, so the two
agree, but the run did not pin the value down. RS2-62a (about 12,700 elements,
the largest model) was stopped after about two hours on the pure-Python solver
without a result, so it is not reported here.
Differences of this size are normal between two meshes of the same requested
size. The linear quad4 and tri3 rows demonstrate volumetric locking (a factor of
safety that reads high); both meshers show it.

## Known limits

* Meshes are not node-for-node identical to the old ones, so figures printed in
  the original documentation (element counts, last digits) differ slightly.
* In dense joint networks with sharp intersection angles, slightly more small
  angles remain than gmsh produced (6.8 % of triangles below 20 degrees against
  3.6 % on the densest corpus model).
* The quad8 interpolation check in the original test suite fails identically in
  the original gmsh version; it is not related to the mesher.
