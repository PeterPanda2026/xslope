"""Two-dimensional unstructured mesh generator for xslope.

This module replaces the external gmsh mesher. It uses only NumPy, SciPy and
shapely, all under permissive (BSD-style) licences.

Pipeline
--------
1. A planar straight-line graph (PSLG) is built from the material-zone rings and
   the constraint lines: unique vertices, unique segments, and every crossing of
   two segments turned into a shared vertex.
2. Every segment is divided according to the size function, so that the spacing
   along it follows the local element size.
3. Each zone is filled with points: first a row along every segment piece (the
   apex of the triangle standing on it), then a triangular lattice on a quadtree
   whose cells match the local size; a greedy filter keeps the points at least
   0.75 local sizes apart and away from the segments.
4. The points are triangulated (scipy.spatial.Delaunay). Missing segments are
   recovered by edge flips, the Delaunay property is restored around them, and
   triangles are assigned to the zone that contains their centroid.
5. The interior points are smoothed and the mesh rebuilt a few times; then a
   triangle with a small angle gets a point at its circumcentre (or centroid)
   where that point is clear of the segments and the other points.
6. For quadrilateral elements the triangles, generated on a square lattice, are
   paired into quadrilaterals (best-shaped pairs first; a triangle left without a
   good partner stays a triangle), and zones that can be swept are meshed as
   structured grids by transfinite interpolation.

The size function is a :class:`SizeField`: the minimum of a global size and any
number of components, each a non-decreasing function of the distance to a
feature (a set of segments, a set of points, a polygon). This is how the old
gmsh size fields were defined, so the same rules carry over.

New file, written for this copy of xslope; licensed under the project's LICENSE.
"""
from __future__ import annotations

import math
from collections import defaultdict, deque

import numpy as np
import shapely
from scipy.spatial import Delaunay, cKDTree

__all__ = ["SizeField", "MeshGenerationError", "generate_mesh"]

#: Triangles with a smaller angle than this get a quality point (step 4b).
QUALITY_MIN_ANGLE = 22.0
#: Rounds of quality points.
QUALITY_ROUNDS = 3
#: Interior lattice spacing as a fraction of the local size. A little under 1
#: because the points kept clear of the boundary leave the rows next to it
#: slightly sparse; calibrated so element counts match a frontal mesher's.
LATTICE_FACTOR = 0.94


class MeshGenerationError(ValueError):
    """The geometry could not be meshed."""


# --------------------------------------------------------------------------
# Size field
# --------------------------------------------------------------------------
class SizeField:
    """Element size as a function of position: ``min(h_max, components...)``.

    Every component is ``(geometry, fn)`` where ``fn`` maps a distance array to a
    size array and is non-decreasing. The distance is 0 on and inside a polygon,
    so a polygon component sets the size inside it.
    """

    def __init__(self, h_max):
        self.h_max = float(h_max)
        self._parts = []            # (geometry, fn)

    def add(self, geometry, fn):
        if geometry is None or geometry.is_empty:
            return
        self._parts.append((geometry, fn))

    def add_threshold(self, geometry, size_min, size_max, dist_min, dist_max):
        """Threshold band: ``size_min`` up to ``dist_min``, rising linearly to
        ``size_max`` at ``dist_max`` and constant beyond."""
        size_min, size_max = float(size_min), float(size_max)
        dist_min, dist_max = float(dist_min), float(dist_max)
        span = max(dist_max - dist_min, 1e-300)

        def fn(d):
            t = np.clip((np.asarray(d, float) - dist_min) / span, 0.0, 1.0)
            return size_min + t * (size_max - size_min)
        self.add(geometry, fn)

    def add_graded(self, geometry, size, growth):
        """``size`` on/inside ``geometry``, growing by ``growth - 1`` per unit
        distance outside it (capped by h_max)."""
        size, slope = float(size), float(growth) - 1.0

        def fn(d):
            return size + slope * np.asarray(d, float)
        self.add(geometry, fn)

    def __call__(self, xy):
        xy = np.atleast_2d(np.asarray(xy, float))
        out = np.full(len(xy), self.h_max)
        if not self._parts or len(xy) == 0:
            return out
        pts = shapely.points(xy[:, 0], xy[:, 1])
        for geom, fn in self._parts:
            out = np.minimum(out, fn(shapely.distance(geom, pts)))
        return out

    def min_in_box(self, xmin, ymin, xmax, ymax):
        """A lower bound of the size anywhere in the box (exact for monotone parts)."""
        val = self.h_max
        if not self._parts:
            return val
        box = shapely.box(xmin, ymin, xmax, ymax)
        for geom, fn in self._parts:
            val = min(val, float(fn(np.array([shapely.distance(geom, box)]))[0]))
        return val

    @property
    def h_min_bound(self):
        """Smallest size any component can return (at distance 0)."""
        val = self.h_max
        for _g, fn in self._parts:
            val = min(val, float(fn(np.array([0.0]))[0]))
        return val


# --------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------
def _orient(ax, ay, bx, by, cx, cy):
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


def _segments_cross(p, q, a, b, eps):
    """Proper crossing of segments pq and ab (shared endpoints do not count)."""
    o1 = _orient(*p, *q, *a)
    o2 = _orient(*p, *q, *b)
    o3 = _orient(*a, *b, *p)
    o4 = _orient(*a, *b, *q)
    return ((o1 > eps and o2 < -eps) or (o1 < -eps and o2 > eps)) and \
           ((o3 > eps and o4 < -eps) or (o3 < -eps and o4 > eps))


class _PSLG:
    """Vertices and segments with tolerance-merged coordinates."""

    def __init__(self, tol):
        self.tol = float(tol)
        self.xy = []                    # vertex coordinates
        self._grid = defaultdict(list)  # coarse hash -> vertex ids
        self.seg = {}                   # (i, j) i<j -> set of tags
        self._cell = max(self.tol * 4.0, 1e-12)

    def vertex(self, x, y):
        x, y = float(x), float(y)
        cx, cy = int(math.floor(x / self._cell)), int(math.floor(y / self._cell))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for vid in self._grid[(cx + dx, cy + dy)]:
                    vx, vy = self.xy[vid]
                    if abs(vx - x) <= self.tol and abs(vy - y) <= self.tol:
                        return vid
        vid = len(self.xy)
        self.xy.append((x, y))
        self._grid[(cx, cy)].append(vid)
        return vid

    def segment(self, i, j, tag):
        if i == j:
            return
        key = (i, j) if i < j else (j, i)
        self.seg.setdefault(key, set()).add(tag)

    def split_crossings(self):
        """Insert a shared vertex at every proper crossing and at every vertex lying
        inside another segment, until the graph is planar."""
        for _round in range(50):
            xy = np.asarray(self.xy, float)
            keys = list(self.seg)
            if not keys:
                return
            a = xy[[k[0] for k in keys]]
            b = xy[[k[1] for k in keys]]
            lo = np.minimum(a, b) - self.tol
            hi = np.maximum(a, b) + self.tol
            order = np.argsort(lo[:, 0])
            splits = defaultdict(set)    # seg index -> vertex ids to insert
            # vertices inside segments
            tree = cKDTree(xy)
            for si, (i, j) in enumerate(keys):
                mid = 0.5 * (xy[i] + xy[j])
                rad = 0.5 * np.hypot(*(xy[j] - xy[i])) + self.tol
                for v in tree.query_ball_point(mid, rad):
                    if v in (i, j):
                        continue
                    if self._on_segment(xy[v], xy[i], xy[j]):
                        splits[si].add(v)
            # proper crossings (sweep on x)
            new_vertices = {}
            active = []
            for idx in order:
                x0 = lo[idx, 0]
                active = [k for k in active if hi[k, 0] >= x0]
                for k in active:
                    if hi[k, 1] < lo[idx, 1] or lo[k, 1] > hi[idx, 1]:
                        continue
                    ki, kj = keys[k]
                    ii, ij = keys[idx]
                    if len({ki, kj, ii, ij}) < 4:
                        continue
                    p, q, r, s = xy[ki], xy[kj], xy[ii], xy[ij]
                    scale = max(np.hypot(*(q - p)), np.hypot(*(s - r)), 1e-300)
                    if _segments_cross(p, q, r, s, 1e-12 * scale * scale):
                        d1, d2 = q - p, s - r
                        den = d1[0] * d2[1] - d1[1] * d2[0]
                        t = ((r[0] - p[0]) * d2[1] - (r[1] - p[1]) * d2[0]) / den
                        pt = p + t * d1
                        vid = new_vertices.get((k, idx))
                        if vid is None:
                            vid = self.vertex(*pt)
                            new_vertices[(k, idx)] = vid
                        splits[k].add(vid)
                        splits[idx].add(vid)
                active.append(idx)
            if not splits:
                return
            xy = np.asarray(self.xy, float)
            for si, vids in splits.items():
                i, j = keys[si]
                tags = self.seg.pop((i, j), None)
                if tags is None:
                    continue
                pi, pj = xy[i], xy[j]
                d = pj - pi
                L2 = float(d @ d) or 1e-300
                chain = sorted(vids, key=lambda v: float((xy[v] - pi) @ d) / L2)
                chain = [i] + [v for v in chain if v not in (i, j)] + [j]
                for u, w in zip(chain[:-1], chain[1:]):
                    for t in tags:
                        self.segment(u, w, t)
        raise MeshGenerationError("could not resolve crossings between zone edges "
                                  "and constraint lines")

    def _on_segment(self, v, p, q):
        d = q - p
        L = float(np.hypot(*d))
        if L <= self.tol:
            return False
        t = float((v - p) @ d) / (L * L)
        if t * L <= self.tol or (1.0 - t) * L <= self.tol:
            return False
        dist = abs(d[0] * (v[1] - p[1]) - d[1] * (v[0] - p[0])) / L
        return dist <= self.tol


# --------------------------------------------------------------------------
# Segment discretisation
# --------------------------------------------------------------------------
def _divide_segment(p, q, size):
    """Points strictly inside pq so that each piece spans about one local size.
    The piece count is the integral of 1/h rounded up, as a mesher that may only
    make an edge finer would."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    L = float(np.hypot(*(q - p)))
    if L <= 0:
        return np.zeros((0, 2))
    hmin = max(size.min_in_box(*np.minimum(p, q), *np.maximum(p, q)), 1e-12)
    m = int(min(max(16, math.ceil(4.0 * L / hmin)), 200000))
    t = np.linspace(0.0, 1.0, m + 1)
    h = size(p[None, :] + t[:, None] * (q - p)[None, :])
    inv = 1.0 / h
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (inv[1:] + inv[:-1]) * (L / m))])
    total = cum[-1]
    n = max(1, int(math.ceil(total * 0.999 - 1e-9)))
    if n == 1:
        return np.zeros((0, 2))
    targets = np.linspace(0.0, total, n + 1)[1:-1]
    ts = np.interp(targets, cum, t)
    return p[None, :] + ts[:, None] * (q - p)[None, :]


# --------------------------------------------------------------------------
# Interior points
# --------------------------------------------------------------------------
def _candidate_points(domain, size, bbox, h_top, square=False):
    """Lattice points on a quadtree whose cells match the local size: triangular
    for a triangle mesh, square for a quadrilateral one."""
    xmin, ymin, xmax, ymax = bbox
    side = max(xmax - xmin, ymax - ymin)
    pts, hs = [], []
    stack = []
    n0 = max(1, int(math.ceil(side / (2.0 * h_top))))
    c = side / n0
    for i in range(int(math.ceil((xmax - xmin) / c)) + 1):
        for j in range(int(math.ceil((ymax - ymin) / c)) + 1):
            stack.append((xmin + i * c, ymin + j * c, c))
    shapely.prepare(domain)
    while stack:
        x0, y0, c = stack.pop()
        cell = shapely.box(x0, y0, x0 + c, y0 + c)
        if not domain.intersects(cell):
            continue
        hmin = size.min_in_box(x0, y0, x0 + c, y0 + c)
        if c > 2.0 * hmin and c > 1e-9:
            h2 = 0.5 * c
            stack.extend([(x0, y0, h2), (x0 + h2, y0, h2), (x0, y0 + h2, h2),
                          (x0 + h2, y0 + h2, h2)])
            continue
        # triangular lattice at the local size, anchored to a global lattice of
        # the same spacing so neighbouring cells of one size line up
        h = float(size(np.array([[x0 + 0.5 * c, y0 + 0.5 * c]]))[0])
        h = max(min(h, c), hmin) * (1.0 if square else LATTICE_FACTOR)
        dy = h if square else h * math.sqrt(3.0) / 2.0
        j0 = int(math.floor(y0 / dy))
        j1 = int(math.ceil((y0 + c) / dy))
        for j in range(j0, j1 + 1):
            yy = j * dy
            if yy < y0 or yy >= y0 + c:
                continue
            off = 0.5 * h if (j % 2 and not square) else 0.0
            i0 = int(math.floor((x0 - off) / h))
            i1 = int(math.ceil((x0 + c - off) / h))
            for i in range(i0, i1 + 1):
                xx = i * h + off
                if x0 <= xx < x0 + c:
                    pts.append((xx, yy))
    if not pts:
        return np.zeros((0, 2))
    return np.asarray(pts, float)


def _layer_points(fixed_xy, sub_segments, square):
    """A first row of points along every segment piece, on both sides: the apex
    of the equilateral triangle (or the far corner of the square) standing on the
    piece. A frontal mesher lays its first row there; it gives the elements next
    to the boundary and to the lines their full size and a good shape."""
    if not sub_segments:
        return np.zeros((0, 2))
    a = fixed_xy[[u for u, _w, _t in sub_segments]]
    b = fixed_xy[[w for _u, w, _t in sub_segments]]
    d = b - a
    nrm = np.stack([-d[:, 1], d[:, 0]], 1)
    mid = 0.5 * (a + b)
    k = 1.0 if square else math.sqrt(3.0) / 2.0
    return np.vstack([mid + k * nrm, mid - k * nrm])


def _filter_points(cand, size, fixed_xy, fixed_h, seg_lines, domain, rng, jitter=0.02,
                   first=None):
    """Keep candidates inside the domain, away from the segments and at least
    0.75 local sizes from one another and from the fixed (segment) vertices."""
    n_first = 0
    if first is not None and len(first):
        cand = np.vstack([first, cand]) if len(cand) else first
        n_first = len(first)
    if len(cand) == 0:
        return cand
    inside = shapely.contains_xy(domain, cand[:, 0], cand[:, 1])
    is_first = np.zeros(len(cand), bool)
    is_first[:n_first] = True
    cand, is_first = cand[inside], is_first[inside]
    if len(cand) == 0:
        return cand
    h = size(cand)
    pts = shapely.points(cand[:, 0], cand[:, 1])
    dseg = shapely.distance(seg_lines, pts)
    keep = dseg >= 0.6 * h
    cand, h, is_first = cand[keep], h[keep], is_first[keep]
    if len(cand) == 0:
        return cand
    # small deterministic jitter: breaks the lattice's co-circular point sets
    if jitter:
        lat = ~is_first
        cand[lat] = cand[lat] + rng.uniform(-jitter, jitter, (int(lat.sum()), 2)) * h[lat, None]
    allxy = np.vstack([fixed_xy, cand])
    allh = np.concatenate([fixed_h, h])
    nf = len(fixed_xy)
    tree = cKDTree(allxy)
    blocked = np.zeros(len(allxy), bool)
    accepted = np.zeros(len(allxy), bool)
    accepted[:nf] = True
    # fixed vertices block first
    for k in range(nf):
        for m in tree.query_ball_point(allxy[k], 0.75 * allh[k]):
            if m >= nf:
                blocked[m] = True
    # the first row goes in before the lattice, finest first within each
    order = nf + np.lexsort((h, ~is_first))
    for k in order:
        if blocked[k]:
            continue
        accepted[k] = True
        for m in tree.query_ball_point(allxy[k], 0.75 * allh[k]):
            if m != k:
                blocked[m] = True
    return allxy[nf:][accepted[nf:]]


# --------------------------------------------------------------------------
# Constrained triangulation
# --------------------------------------------------------------------------
class _Tri:
    """Mutable triangulation with an edge -> triangles map."""

    def __init__(self, xy, simplices):
        self.xy = xy
        self.t = [list(map(int, s)) for s in simplices]
        self.alive = [True] * len(self.t)
        self.edges = defaultdict(set)
        for k, tri in enumerate(self.t):
            self._link(k)

    @staticmethod
    def key(a, b):
        return (a, b) if a < b else (b, a)

    def _link(self, k):
        a, b, c = self.t[k]
        for e in ((a, b), (b, c), (c, a)):
            self.edges[self.key(*e)].add(k)

    def _unlink(self, k):
        a, b, c = self.t[k]
        for e in ((a, b), (b, c), (c, a)):
            s = self.edges.get(self.key(*e))
            if s is not None:
                s.discard(k)
                if not s:
                    del self.edges[self.key(*e)]

    def third(self, k, a, b):
        for v in self.t[k]:
            if v != a and v != b:
                return v
        raise RuntimeError

    def flip(self, a, b):
        """Flip the edge ab shared by two triangles; returns the new edge or None."""
        tris = self.edges.get(self.key(a, b))
        if not tris or len(tris) != 2:
            return None
        k1, k2 = tuple(tris)
        c = self.third(k1, a, b)
        d = self.third(k2, a, b)
        xy = self.xy
        # convexity of quad a c b d: c and d on opposite sides of ab, a and b on
        # opposite sides of cd
        o1 = _orient(*xy[c], *xy[d], *xy[a])
        o2 = _orient(*xy[c], *xy[d], *xy[b])
        if not ((o1 > 0 > o2) or (o1 < 0 < o2)):
            return None
        self._unlink(k1)
        self._unlink(k2)
        self.t[k1] = self._ccw([c, d, a])
        self.t[k2] = self._ccw([d, c, b])
        self._link(k1)
        self._link(k2)
        return (c, d)

    def _ccw(self, tri):
        a, b, c = tri
        if _orient(*self.xy[a], *self.xy[b], *self.xy[c]) < 0:
            return [a, c, b]
        return [a, b, c]

    def incircle_bad(self, a, b):
        """True when the edge ab is not locally Delaunay."""
        tris = self.edges.get(self.key(a, b))
        if not tris or len(tris) != 2:
            return False
        k1, k2 = tuple(tris)
        c = self.third(k1, a, b)
        d = self.third(k2, a, b)
        p = self.xy
        tri = self._ccw([a, b, c])
        (ax, ay), (bx, by), (cx, cy) = p[tri[0]], p[tri[1]], p[tri[2]]
        dx, dy = p[d]
        m = np.array([[ax - dx, ay - dy, (ax - dx) ** 2 + (ay - dy) ** 2],
                      [bx - dx, by - dy, (bx - dx) ** 2 + (by - dy) ** 2],
                      [cx - dx, cy - dy, (cx - dx) ** 2 + (cy - dy) ** 2]])
        scale = max(abs(m[:, 2]).max(), 1e-300)
        return np.linalg.det(m) > 1e-10 * scale * scale


def _recover_segments(tri, segments, xy):
    """Make every segment an edge of the triangulation (Sloan's flip method), then
    restore the constrained Delaunay property around the flipped edges.
    Returns the list of segments that could not be recovered."""
    constrained = {tri.key(i, j) for i, j in segments}
    missing = [s for s in constrained if s not in tri.edges]
    touched = deque()
    failed = []
    if missing:
        T = np.asarray([tri.t[k] for k in range(len(tri.t))])
        tri_lo = np.min(xy[T], axis=1)
        tri_hi = np.max(xy[T], axis=1)
    for a, b in missing:
        pa, pb = xy[a], xy[b]
        L = float(np.hypot(*(pb - pa)))
        eps = 1e-12 * L * L
        lo, hi = np.minimum(pa, pb), np.maximum(pa, pb)
        cand = np.nonzero(np.all(tri_hi >= lo, axis=1) & np.all(tri_lo <= hi, axis=1))[0]
        queue = deque()
        seen = set()
        for k in cand:
            tk = tri.t[k]
            for e in ((tk[0], tk[1]), (tk[1], tk[2]), (tk[2], tk[0])):
                ke = tri.key(*e)
                if ke in seen:
                    continue
                seen.add(ke)
                if a in ke or b in ke:
                    continue
                if _segments_cross(xy[ke[0]], xy[ke[1]], pa, pb, eps):
                    queue.append(ke)
        guard = 0
        limit = 50 * (len(queue) + 1) ** 2 + 1000
        while queue and guard < limit:
            guard += 1
            e = queue.popleft()
            if e not in tri.edges:
                continue
            if not _segments_cross(xy[e[0]], xy[e[1]], pa, pb, eps):
                continue
            new = tri.flip(*e)
            if new is None:
                queue.append(e)
                continue
            ne = tri.key(*new)
            touched.append(ne)
            if ne != (min(a, b), max(a, b)) and \
                    _segments_cross(xy[ne[0]], xy[ne[1]], pa, pb, eps):
                queue.append(ne)
        if tri.key(a, b) not in tri.edges:
            failed.append((a, b))
        # bounding boxes of the triangles changed by the flips
        T = np.asarray(tri.t)
        tri_lo = np.min(xy[T], axis=1)
        tri_hi = np.max(xy[T], axis=1)
    # Lawson flips around the recovered edges (constrained edges never flip)
    guard = 0
    while touched and guard < 200000:
        guard += 1
        e = touched.popleft()
        if e in constrained or e not in tri.edges:
            continue
        if tri.incircle_bad(*e):
            tris = tri.edges[e]
            quad = set()
            for k in tris:
                quad.update(tri.t[k])
            new = tri.flip(*e)
            if new is not None:
                for u in quad:
                    for v in quad:
                        if u < v and (u, v) != tri.key(*new) and (u, v) in tri.edges:
                            touched.append((u, v))
    return failed


def _triangulate(xy, segments, rng):
    """Constrained Delaunay triangulation of xy with the given segments. A segment
    that cannot be recovered is split at its midpoint and the whole thing redone."""
    xy = np.asarray(xy, float)
    segments = [tuple(s) for s in segments]
    for _attempt in range(20):
        dl = Delaunay(xy, qhull_options="Qbb Qc Qz Q12")
        simp = dl.simplices
        # drop flat triangles: the convex hull's triangles across a row of
        # collinear boundary points have an area of rounding size, and a flat
        # element is never part of a valid mesh
        p = xy[simp]
        area = 0.5 * ((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1])
                      - (p[:, 1, 1] - p[:, 0, 1]) * (p[:, 2, 0] - p[:, 0, 0]))
        lmax2 = np.max(np.stack([((p[:, 1] - p[:, 0]) ** 2).sum(1),
                                 ((p[:, 2] - p[:, 1]) ** 2).sum(1),
                                 ((p[:, 0] - p[:, 2]) ** 2).sum(1)], 1), 1)
        simp = simp[np.abs(area) > 1e-9 * lmax2]
        tri = _Tri(xy, simp)
        for k in range(len(tri.t)):
            tri.t[k] = tri._ccw(tri.t[k])
        failed = _recover_segments(tri, segments, xy)
        if not failed:
            return xy, tri, segments
        new_xy = list(map(tuple, xy))
        segs = set(segments)
        for a, b in failed:
            m = 0.5 * (xy[a] + xy[b])
            vid = len(new_xy)
            new_xy.append(tuple(m))
            segs.discard((a, b))
            segs.discard((b, a))
            segs.add((a, vid))
            segs.add((vid, b))
        xy = np.asarray(new_xy, float)
        segments = list(segs)
    raise MeshGenerationError("could not recover the zone edges and constraint lines "
                              "in the triangulation")


# --------------------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------------------
def generate_mesh(polygons, region_ids, lines, size, quads=False, sweeps=None,
                  divisions=None, smooth_steps=3, tol=None, seed=12345):
    """Mesh the zones.

    Parameters
    ----------
    polygons   : list of rings, each a list of (x, y) (closing point optional).
    region_ids : one id per polygon.
    lines      : list of polylines (lists of (x, y)) that the mesh must follow.
    size       : SizeField; the requested element size.
    quads      : return a quadrilateral-dominant mesh: triangles generated on a
                 square lattice are paired into quadrilaterals, best-shaped pairs
                 first; a triangle with no good partner is kept.
    sweeps     : quads only. ``{polygon index: [4 corner (x, y)]}`` -- zones meshed
                 as a structured grid (transfinite interpolation between the four
                 sides). A zone whose opposite sides do not carry equal node
                 counts is meshed free instead.
    divisions  : ``{frozenset({(x, y), (x, y)}) rounded to 9 digits: n}`` -- the
                 number of equal pieces a zone edge is divided into, overriding
                 the size field (the structured zones' edges).

    Returns
    -------
    nodes      : (n, 2) float array
    elements   : list of node-index lists (3 or 4 nodes)
    regions    : (m,) region id of each element
    lines_1d   : list, per input line, of (i, j) node pairs in order along the line
    """
    rings = []
    for ring in polygons:
        pts = [tuple(map(float, p)) for p in ring]
        if len(pts) > 1 and abs(pts[0][0] - pts[-1][0]) < 1e-14 and \
                abs(pts[0][1] - pts[-1][1]) < 1e-14:
            pts = pts[:-1]
        rings.append(pts)
    all_pts = np.asarray([p for r in rings for p in r], float)
    if len(all_pts) == 0:
        raise MeshGenerationError("no zones to mesh")
    extent = float(np.max(all_pts.max(0) - all_pts.min(0)))
    if tol is None:
        # Points this close are one point, and a point this close to a segment lies
        # on it. The geometry arrives with rounding of about 1e-7 (intersection
        # points computed upstream), so the tolerance follows the element size,
        # never finer than the extent's floating-point noise and never a
        # thousandth of the smallest element or more.
        tol = max(1e-9 * max(extent, 1.0), 1e-6 * size.h_max)
        tol = min(tol, 1e-3 * size.h_min_bound)
    tol = float(tol)
    divisions = divisions or {}
    sweeps = dict(sweeps or {}) if quads else {}

    # 1. planar graph
    g = _PSLG(tol)
    ring_ids = []
    for ri, ring in enumerate(rings):
        ids = [g.vertex(x, y) for x, y in ring]
        clean = [v for k, v in enumerate(ids) if v != ids[k - 1]] if len(ids) > 1 else ids
        ring_ids.append(clean)
        for k in range(len(clean)):
            g.segment(clean[k], clean[(k + 1) % len(clean)], ("zone", ri))
    for li, line in enumerate(lines or []):
        ids = [g.vertex(x, y) for x, y in line]
        for u, w in zip(ids[:-1], ids[1:]):
            g.segment(u, w, ("line", li))
    g.split_crossings()

    zone_geoms = []
    for ring in rings:
        poly = shapely.Polygon(ring)
        if not poly.is_valid:
            poly = shapely.make_valid(poly)
        zone_geoms.append(poly)
    domain = shapely.union_all(zone_geoms)
    if domain.is_empty or domain.area <= 0:
        raise MeshGenerationError("the zones have no area")
    for z in zone_geoms:
        shapely.prepare(z)

    rng = np.random.default_rng(seed)

    # 2. divide the segments
    def div_key(p, q):
        return frozenset([(round(p[0], 9), round(p[1], 9)), (round(q[0], 9), round(q[1], 9))])

    xy = list(g.xy)
    sub_segments = []                       # (i, j, tags)
    for (i, j), tags in g.seg.items():
        n_div = divisions.get(div_key(xy[i], xy[j]))
        if n_div:
            n_div = int(n_div)
            p, q = np.asarray(xy[i], float), np.asarray(xy[j], float)
            inner = [p + (q - p) * k / n_div for k in range(1, n_div)]
        else:
            inner = _divide_segment(xy[i], xy[j], size)
        chain = [i]
        for p in inner:
            chain.append(len(xy))
            xy.append((float(p[0]), float(p[1])))
        chain.append(j)
        for u, w in zip(chain[:-1], chain[1:]):
            sub_segments.append((u, w, tags))
    fixed_xy = np.asarray(xy, float)
    n_fixed = len(fixed_xy)
    fixed_h = size(fixed_xy)
    seg_lines = shapely.MultiLineString(
        [[fixed_xy[u], fixed_xy[w]] for u, w, _t in sub_segments])

    # 2b. structured zones: the four sides as node chains, checked for a grid
    grids = {}
    for zi, corners in sweeps.items():
        sides = _zone_sides(zi, corners, ring_ids[zi], sub_segments, g, fixed_xy)
        if sides is None:
            continue
        s0, s1, s2, s3 = sides
        if len(s0) != len(s2) or len(s1) != len(s3) or len(s0) < 2 or len(s1) < 2:
            continue
        grids[zi] = sides

    # 3. interior points (none inside a structured zone)
    free_geoms = [z for zi, z in enumerate(zone_geoms) if zi not in grids]
    free_domain = shapely.union_all(free_geoms) if free_geoms else shapely.Polygon()
    if not free_domain.is_empty:
        shapely.prepare(free_domain)
        cand = _candidate_points(free_domain, size, free_domain.bounds, size.h_max,
                                 square=quads)
        first = _layer_points(fixed_xy, sub_segments, quads)
        interior = _filter_points(cand, size, fixed_xy, fixed_h, seg_lines,
                                  free_domain, rng, jitter=0.0 if quads else 0.02,
                                  first=first)
    else:
        interior = np.zeros((0, 2))
    pts = np.vstack([fixed_xy, interior]) if len(interior) else fixed_xy.copy()
    segs = [(u, w) for u, w, _t in sub_segments]
    grid_zones = list(grids)

    def build(points, segments):
        points, tri, segments = _triangulate(points, segments, rng)
        T = np.asarray(tri.t, int).reshape(-1, 3)
        cen = points[T].mean(axis=1)
        reg = np.full(len(T), -1, int)
        for ri, z in enumerate(zone_geoms):
            todo = reg < 0
            if not todo.any():
                break
            inside = shapely.contains_xy(z, cen[todo, 0], cen[todo, 1])
            idx = np.nonzero(todo)[0][inside]
            reg[idx] = ri
        keep = (reg >= 0) & ~np.isin(reg, grid_zones)
        return points, T[keep], reg[keep], segments

    points, T, reg, segs = build(pts, segs)

    # 4. smoothing: move each free point toward the centroid of its neighbours,
    #    keeping it inside its zone and clear of the segments, then rebuild.
    #    A square lattice is already what the quad pairing wants, so there only
    #    the points next to a segment, which the lattice left irregular, move.
    for _step in range(int(smooth_steps)):
        n = len(points)
        free = np.ones(n, bool)
        free[:n_fixed] = False
        for u, w in segs:
            free[u] = free[w] = False
        if not free.any() or len(T) == 0:
            break
        nb_sum = np.zeros((n, 2))
        nb_cnt = np.zeros(n)
        for a, b in ((0, 1), (1, 2), (2, 0)):
            np.add.at(nb_sum, T[:, a], points[T[:, b]])
            np.add.at(nb_cnt, T[:, a], 1.0)
            np.add.at(nb_sum, T[:, b], points[T[:, a]])
            np.add.at(nb_cnt, T[:, b], 1.0)
        mv = free & (nb_cnt > 0)
        if quads:
            near = np.zeros(n, bool)
            fixed_mask = ~free
            for a, b in ((0, 1), (1, 2), (2, 0)):
                near[T[:, a][fixed_mask[T[:, b]]]] = True
                near[T[:, b][fixed_mask[T[:, a]]]] = True
            mv &= near
        idx = np.nonzero(mv)[0]
        if len(idx) == 0:
            break
        cand_xy = nb_sum[idx] / nb_cnt[idx][:, None]
        ok = shapely.contains_xy(free_domain, cand_xy[:, 0], cand_xy[:, 1])
        h = size(cand_xy)
        dseg = shapely.distance(seg_lines, shapely.points(cand_xy[:, 0], cand_xy[:, 1]))
        ok &= dseg >= 0.35 * h
        new_points = points.copy()
        new_points[idx[ok]] = cand_xy[ok]
        points, T, reg, segs = build(new_points, segs)

    # 4b. quality: a triangle with a small angle gets a point at its circumcentre
    #     (or, where that is unusable, its centroid) when the point lies inside a
    #     free zone and clear of the segments and of the other points; then the
    #     mesh is rebuilt. Angles the geometry itself imposes (two segments
    #     meeting at a sharp angle) cannot be improved and are left alone.
    for _round in range(QUALITY_ROUNDS):
        if len(T) == 0:
            break
        added = _quality_points(points, T, size, seg_lines, free_domain)
        if len(added) == 0:
            break
        points, T, reg, segs = build(np.vstack([points, added]), segs)

    # 5. quadrilaterals: pair triangles, then the structured grids
    if quads:
        constrained = {(min(u, w), max(u, w)) for u, w in segs}
        elements, elem_reg = _pair_triangles(points, T, reg, constrained)
        plist = [tuple(p) for p in points]
        for zi, sides in grids.items():
            q = _transfinite_grid(plist, sides)
            elements += q
            elem_reg += [zi] * len(q)
        points = np.asarray(plist, float)
    else:
        elements = [list(map(int, t)) for t in T]
        elem_reg = list(map(int, reg))

    # drop points no element uses (outside every zone)
    used = np.zeros(len(points), bool)
    for e in elements:
        used[e] = True
    remap = -np.ones(len(points), int)
    remap[used] = np.arange(int(used.sum()))
    points = points[used]
    elements = [[int(remap[v]) for v in e] for e in elements]
    segs = [(int(remap[u]), int(remap[w])) for u, w in segs if used[u] and used[w]]

    lines_1d = _line_chains(points, segs, lines or [], tol)
    regions = np.asarray([region_ids[r] for r in elem_reg])
    return points, elements, regions, lines_1d


def _min_angles(P, T):
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]

    def ang(u, v, w):
        x, y = v - u, w - u
        cos = (x * y).sum(1) / np.maximum(np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1), 1e-300)
        return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
    return np.min(np.stack([ang(a, b, c), ang(b, c, a), ang(c, a, b)], 1), 1)


def _quality_points(P, T, size, seg_lines, free_domain):
    """Points to add at the triangles whose smallest angle is under
    QUALITY_MIN_ANGLE: the circumcentre where it is usable, else the centroid."""
    mn = _min_angles(P, T)
    bad = np.nonzero(mn < QUALITY_MIN_ANGLE)[0]
    if len(bad) == 0 or free_domain.is_empty:
        return np.zeros((0, 2))
    a, b, c = P[T[bad, 0]], P[T[bad, 1]], P[T[bad, 2]]
    d = 2.0 * (a[:, 0] * (b[:, 1] - c[:, 1]) + b[:, 0] * (c[:, 1] - a[:, 1])
               + c[:, 0] * (a[:, 1] - b[:, 1]))
    ok = np.abs(d) > 1e-300
    d = np.where(ok, d, 1.0)
    aa, bb, cc = (a ** 2).sum(1), (b ** 2).sum(1), (c ** 2).sum(1)
    ux = (aa * (b[:, 1] - c[:, 1]) + bb * (c[:, 1] - a[:, 1]) + cc * (a[:, 1] - b[:, 1])) / d
    uy = (aa * (c[:, 0] - b[:, 0]) + bb * (a[:, 0] - c[:, 0]) + cc * (b[:, 0] - a[:, 0])) / d
    circ = np.stack([ux, uy], 1)
    cent = (a + b + c) / 3.0
    tree = cKDTree(P)
    chosen = []
    for k in range(len(bad)):
        for cand, clearance in ((circ[k], 0.5), (cent[k], 0.35)):
            if not ok[k] and cand is circ[k]:
                continue
            if not np.all(np.isfinite(cand)):
                continue
            if not shapely.contains_xy(free_domain, cand[0], cand[1]):
                continue
            h = float(size(cand[None, :])[0])
            if float(shapely.distance(seg_lines, shapely.Point(cand))) < 0.35 * h:
                continue
            if tree.query(cand)[0] < clearance * h:
                continue
            chosen.append(cand)
            break
    if not chosen:
        return np.zeros((0, 2))
    chosen = np.asarray(chosen)
    # keep the new points apart from one another as well
    hs = size(chosen)
    keep = np.ones(len(chosen), bool)
    t2 = cKDTree(chosen)
    for k in range(len(chosen)):
        if not keep[k]:
            continue
        for m in t2.query_ball_point(chosen[k], 0.5 * hs[k]):
            if m > k:
                keep[m] = False
    return chosen[keep]


def _zone_sides(zi, corners, ring, sub_segments, g, xy):
    """The four sides of zone ``zi`` as node chains, corner to corner, in ring
    order; None when the corners cannot be found on its boundary."""
    adj = defaultdict(list)
    for u, w, tags in sub_segments:
        if ("zone", zi) in tags:
            adj[u].append(w)
            adj[w].append(u)
    corner_ids = []
    for c in corners:
        d = np.hypot(xy[:, 0] - c[0], xy[:, 1] - c[1])
        k = int(np.argmin(d))
        if d[k] > 10 * g.tol or k not in adj:
            return None
        corner_ids.append(k)
    if len(set(corner_ids)) != 4:
        return None
    start = corner_ids[0]
    if start not in ring:
        return None
    k0 = ring.index(start)
    toward = ring[(k0 + 1) % len(ring)]
    # the first step goes to the neighbour lying along start -> toward
    p, q = xy[start], xy[toward]
    best, bestd = None, None
    for nb in adj[start]:
        v = xy[nb] - p
        d = q - p
        cross = abs(v[0] * d[1] - v[1] * d[0])
        if float(v @ d) > 0 and (bestd is None or cross < bestd):
            best, bestd = nb, cross
    if best is None:
        return None
    loop = [start, best]
    guard = 0
    while loop[-1] != start and guard < 10 * len(xy):
        guard += 1
        cur, prev = loop[-1], loop[-2]
        nxt = [v for v in adj[cur] if v != prev]
        if len(nxt) != 1:
            return None
        loop.append(nxt[0])
    if loop[-1] != start:
        return None
    loop = loop[:-1]
    pos = [loop.index(c) if c in loop else -1 for c in corner_ids]
    if min(pos) < 0 or pos != sorted(pos):
        return None
    sides = []
    for k in range(4):
        a = pos[k]
        if k < 3:
            sides.append(loop[a:pos[k + 1] + 1])
        else:
            sides.append(loop[a:] + [loop[0]])
    return sides


def _transfinite_grid(points, sides):
    """Quadrilaterals filling the zone bounded by ``sides`` (four corner-to-corner
    node chains, in order around the boundary) by transfinite interpolation.
    New interior nodes are appended to ``points`` (a list of (x, y))."""
    s0, s1, s2, s3 = sides
    n, m = len(s0) - 1, len(s1) - 1
    bottom, right = s0, s1
    top = list(reversed(s2))
    left = list(reversed(s3))
    P = np.asarray(points, float)
    grid = [[None] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        grid[i][0] = bottom[i]
        grid[i][m] = top[i]
    for j in range(m + 1):
        grid[0][j] = left[j]
        grid[n][j] = right[j]
    c00, cn0, c0m, cnm = P[bottom[0]], P[bottom[n]], P[top[0]], P[top[n]]
    for i in range(1, n):
        u = i / n
        for j in range(1, m):
            v = j / m
            pt = ((1 - v) * P[bottom[i]] + v * P[top[i]]
                  + (1 - u) * P[left[j]] + u * P[right[j]]
                  - ((1 - u) * (1 - v) * c00 + u * (1 - v) * cn0
                     + (1 - u) * v * c0m + u * v * cnm))
            grid[i][j] = len(points)
            points.append((float(pt[0]), float(pt[1])))
    quads = []
    for i in range(n):
        for j in range(m):
            quads.append([grid[i][j], grid[i + 1][j], grid[i + 1][j + 1], grid[i][j + 1]])
    return quads


def _quad_quality(P, quad):
    """1 for a quadrilateral with square corners, falling to 0 as any corner
    departs from 90 degrees by 90; -1 when the quadrilateral is not convex."""
    worst = 0.0
    sign = None
    for k in range(4):
        a, b, c = P[quad[k - 1]], P[quad[k]], P[quad[(k + 1) % 4]]
        u, v = a - b, c - b
        cr = u[0] * v[1] - u[1] * v[0]
        if cr == 0:
            return -1.0
        s = cr > 0
        if sign is None:
            sign = s
        elif s != sign:
            return -1.0
        ang = math.degrees(math.atan2(abs(cr), float(u @ v)))
        worst = max(worst, abs(ang - 90.0))
    return 1.0 - worst / 90.0


def _pair_triangles(points, T, reg, constrained, min_quality=0.3):
    """Pair neighbouring triangles of one zone into quadrilaterals, best pairs
    first, never across a segment. Unpaired triangles are kept."""
    P = np.asarray(points, float)
    edge_tris = defaultdict(list)
    for k, (a, b, c) in enumerate(T):
        for e in ((a, b), (b, c), (c, a)):
            edge_tris[(min(e), max(e))].append(k)
    cands = []
    for e, ts in edge_tris.items():
        if len(ts) != 2 or e in constrained:
            continue
        k1, k2 = ts
        if reg[k1] != reg[k2]:
            continue
        a, b = e
        c = [v for v in T[k1] if v != a and v != b][0]
        d = [v for v in T[k2] if v != a and v != b][0]
        quad = [int(a), int(c), int(b), int(d)]
        q = _quad_quality(P, quad)
        if q >= min_quality:
            cands.append((q, k1, k2, quad))
    cands.sort(key=lambda z: (-z[0], z[1], z[2]))
    used = np.zeros(len(T), bool)
    elements, regions = [], []
    for _q, k1, k2, quad in cands:
        if used[k1] or used[k2]:
            continue
        used[k1] = used[k2] = True
        elements.append(quad)
        regions.append(int(reg[k1]))
    for k in np.nonzero(~used)[0]:
        elements.append(list(map(int, T[k])))
        regions.append(int(reg[k]))
    return elements, regions


def _line_chains(points, segs, lines, tol):
    """For each input line, the mesh edges lying on it, ordered along it."""
    if not lines:
        return []
    seg_arr = np.asarray(segs, int) if segs else np.zeros((0, 2), int)
    out = []
    for line in lines:
        geom = shapely.LineString([tuple(map(float, p)) for p in line])
        if len(seg_arr) == 0:
            out.append([])
            continue
        scale = max(geom.length, 1.0)
        a = points[seg_arr[:, 0]]
        b = points[seg_arr[:, 1]]
        mids = 0.5 * (a + b)
        on = ((shapely.distance(geom, shapely.points(mids[:, 0], mids[:, 1])) <= 1e-7 * scale)
              & (shapely.distance(geom, shapely.points(a[:, 0], a[:, 1])) <= 1e-7 * scale)
              & (shapely.distance(geom, shapely.points(b[:, 0], b[:, 1])) <= 1e-7 * scale))
        sel = seg_arr[on]
        if len(sel) == 0:
            out.append([])
            continue
        su = shapely.line_locate_point(geom, shapely.points(points[sel[:, 0], 0], points[sel[:, 0], 1]))
        sw = shapely.line_locate_point(geom, shapely.points(points[sel[:, 1], 0], points[sel[:, 1], 1]))
        order = np.argsort(0.5 * (su + sw), kind="stable")
        pairs = []
        for k in order:
            u, w = int(sel[k, 0]), int(sel[k, 1])
            pairs.append((u, w) if su[k] <= sw[k] else (w, u))
        out.append(pairs)
    return out
