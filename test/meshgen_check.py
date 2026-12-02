"""Standing checks on the built-in mesher (xslope/meshgen.py), on synthetic
geometry only, so they run from a bare checkout.

For every element family (tri3, tri6, quad4, quad8, quad9):
  * the elements tile each zone exactly (summed area equals the zone area) and
    carry that zone's material;
  * the mesh conforms: every element edge is shared by at most two elements, and
    the edges used once lie on the outer boundary;
  * no element is inverted;
  * a reinforcement line that crosses a material boundary is meshed as a chain
    of 1D elements lying on element edges, end to end along the whole line.
Also:
  * a refinement band around the line makes the elements near it smaller;
  * quad_style='structured' meshes a rectangular block as an exact grid;
  * the same input gives the same mesh, run to run.

Run standalone with ``python test/meshgen_check.py``.
New file, written for this copy of xslope; licensed under the project's LICENSE.
"""
import contextlib
import io
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

ZONE_A = [(0.0, 0.0), (60.0, 0.0), (60.0, 10.0), (0.0, 10.0)]
ZONE_B = [(0.0, 10.0), (60.0, 10.0), (60.0, 20.0), (40.0, 20.0), (20.0, 30.0), (0.0, 30.0)]
# A nail from the slope face down into the foundation, crossing the zone boundary.
LINE = [(30.0, 25.0), (48.0, 4.0)]


def _quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def _area(poly):
    x, y = np.asarray(poly, float).T
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _corners(mesh, i):
    n = 4 if mesh["element_types"][i] in (4, 8, 9) else 3
    return [int(v) for v in mesh["elements"][i][:n]]


def _signed_area(P, ring):
    x, y = P[ring, 0], P[ring, 1]
    return 0.5 * (np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _on_segment(p, a, b, tol=1e-7):
    p, a, b = map(np.asarray, (p, a, b))
    d = b - a
    t = float((p - a) @ d) / float(d @ d)
    return -tol <= t <= 1 + tol and np.hypot(*(a + t * d - p)) <= tol * max(1.0, np.hypot(*d))


def check_family(build, et, failures):
    mesh = _quiet(build, [{"coords": ZONE_A, "mat_id": 0}, {"coords": ZONE_B, "mat_id": 1}],
                  2.0, et, lines=[list(LINE)])
    P = mesh["nodes"]
    areas = {1: 0.0, 2: 0.0}
    edges = {}
    for i in range(len(mesh["elements"])):
        ring = _corners(mesh, i)
        a = _signed_area(P, ring)
        if a <= 0:
            failures.append(f"{et}: element {i} is inverted or flat (area {a:.3g})")
        areas[int(mesh["element_materials"][i])] = areas.get(int(mesh["element_materials"][i]), 0) + a
        for k in range(len(ring)):
            e = (min(ring[k], ring[k - 1]), max(ring[k], ring[k - 1]))
            edges[e] = edges.get(e, 0) + 1
    for mat, poly in ((1, ZONE_A), (2, ZONE_B)):
        if abs(areas.get(mat, 0) - _area(poly)) > 1e-8 * _area(poly):
            failures.append(f"{et}: material {mat} covers {areas.get(mat, 0):.6f}, "
                            f"the zone is {_area(poly):.6f}")
    outer = [(0, 0), (60, 0), (60, 20), (40, 20), (20, 30), (0, 30)]
    over = [e for e, c in edges.items() if c > 2]
    if over:
        failures.append(f"{et}: {len(over)} edges are shared by more than two elements")
    for e, c in edges.items():
        if c == 1:
            mid = 0.5 * (P[e[0]] + P[e[1]])
            if not any(_on_segment(mid, outer[k], outer[(k + 1) % len(outer)])
                       for k in range(len(outer))):
                failures.append(f"{et}: edge {e} at {mid.round(3)} is open inside the domain")
                break
    e1d = mesh.get("elements_1d")
    if e1d is None or len(e1d) == 0:
        failures.append(f"{et}: the line produced no 1D elements")
        return
    length = 0.0
    for el in e1d:
        a, b = int(el[0]), int(el[1])
        if (min(a, b), max(a, b)) not in edges:
            failures.append(f"{et}: 1D element {a}-{b} is not on an element edge")
            break
        if not (_on_segment(P[a], *LINE) and _on_segment(P[b], *LINE)):
            failures.append(f"{et}: 1D element {a}-{b} is off the line")
            break
        length += float(np.hypot(*(P[b] - P[a])))
    want = float(np.hypot(LINE[1][0] - LINE[0][0], LINE[1][1] - LINE[0][1]))
    if abs(length - want) > 1e-8 * want:
        failures.append(f"{et}: the 1D elements cover {length:.6f} of a {want:.6f} line")


def check_refinement(build, failures):
    zones = [{"coords": ZONE_A, "mat_id": 0}, {"coords": ZONE_B, "mat_id": 1}]
    plain = _quiet(build, zones, 2.0, "tri3", lines=[list(LINE)])
    fine = _quiet(build, zones, 2.0, "tri3", lines=[list(LINE)], refine_factor=4.0,
                  refine_features=["reinforcement"])

    def near_size(mesh):
        P = mesh["nodes"]
        e1 = mesh["elements_1d"]
        return float(np.median([np.hypot(*(P[int(b)] - P[int(a)])) for a, b, _ in e1]))
    s0, s1 = near_size(plain), near_size(fine)
    if not s1 < 0.5 * s0:
        failures.append(f"refinement: elements along the line {s1:.3f} with refine_factor=4, "
                        f"{s0:.3f} without")
    if not len(fine["elements"]) > len(plain["elements"]):
        failures.append("refinement: the refined mesh is not larger")


def check_structured(build, failures):
    block = [(0.0, 0.0), (20.0, 0.0), (20.0, 10.0), (0.0, 10.0)]
    mesh = _quiet(build, [block], 1.0, "quad4", quad_style="structured")
    types = set(int(t) for t in mesh["element_types"])
    if types != {4} or len(mesh["elements"]) != 200:
        failures.append(f"structured: a 20x10 block at size 1 gave {len(mesh['elements'])} "
                        f"elements of types {sorted(types)}, not 200 quads")


def check_determinism(build, failures):
    zones = [{"coords": ZONE_A, "mat_id": 0}, {"coords": ZONE_B, "mat_id": 1}]
    for et in ("tri6", "quad8"):
        m1 = _quiet(build, zones, 2.0, et, lines=[list(LINE)])
        m2 = _quiet(build, zones, 2.0, et, lines=[list(LINE)])
        for key in ("nodes", "elements", "element_types", "element_materials"):
            if not np.array_equal(np.asarray(m1[key]), np.asarray(m2[key])):
                failures.append(f"determinism/{et}: '{key}' differs between two runs")


def run():
    from xslope.mesh import build_mesh_from_polygons as build
    failures = []
    for et in ("tri3", "tri6", "quad4", "quad8", "quad9"):
        check_family(build, et, failures)
    check_refinement(build, failures)
    check_structured(build, failures)
    check_determinism(build, failures)
    return failures


if __name__ == "__main__":
    problems = run()
    if problems:
        print("FAILURES:")
        for p in problems:
            print("  -", p)
        sys.exit(1)
    print("meshgen checks: OK")
