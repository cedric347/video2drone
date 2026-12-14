"""
relief_vue.py — décor LiDAR HD (IGN) pour la visionneuse 3D.

Le relief chargé par la page Carte (MNT : sol nu, MNS : sol + arbres + bâtiments, grilles à 1 m en Lambert-93) est
ramené dans le repère de l'analyse (est, nord, haut à l'échelle ×1) en défaisant le placement : position, orientation,
taille, hauteur et bascule. La visionneuse le pose alors dans son propre groupe 3D, sous le tracé et le nuage de points :
  - le sol en maillage ombré (eau en bleu) ;
  - ce qui dépasse du sol de plus de 1,5 m (arbres, bâtiments) en nuage de points coloré par la hauteur.
"""
import json
import math
import os

import numpy as np

import carte_placement as CP

RAD = math.pi / 180
R_TERRE = 6378137.0
PAS_SOL = 2            # une maille du sol tous les 2 m
MAX_POINTS = 90000


def _bilineaire(g, c, r):
    h, w = g.shape
    if not (0 <= c <= w - 1 and 0 <= r <= h - 1):
        return float('nan')
    c0, r0 = int(c), int(r)
    c1, r1 = min(c0 + 1, w - 1), min(r0 + 1, h - 1)
    a, b = c - c0, r - r0
    return float((g[r0, c0] * (1 - a) + g[r0, c1] * a) * (1 - b) + (g[r1, c0] * (1 - a) + g[r1, c1] * a) * b)


def _lire_grilles(dos, m):
    h, w = m['h'], m['w']
    mnt = np.fromfile(os.path.join(dos, 'mnt.f32'), '<f4').reshape(h, w)
    mns = np.fromfile(os.path.join(dos, 'mns.f32'), '<f4').reshape(h, w)
    pe = os.path.join(dos, 'eau.u8')
    eau = np.fromfile(pe, np.uint8).reshape(h, w) if os.path.exists(pe) else np.zeros((h, w), np.uint8)
    return mnt, mns, eau


def _vers_analyse(E, N, Z, P, pl):
    """Positions réelles (est, nord, haut au-dessus du sol du départ ; mètres) → repère de l'analyse.
    Inverse exact de carte_placement.placer_complet (et de placeur() dans carte.html)."""
    k = max(float(pl.get('echelle', 1.0)), 1e-6)
    th = math.radians(float(pl.get('cap', 0.0)))
    c, s = math.cos(th), math.sin(th)
    x = E * c - N * s
    y = E * s + N * c
    P0 = P[0]
    q = np.stack([x / k, y / k, (Z - float(pl.get('hauteur', 0.0) or 0.0)) / k - P0[2]], axis=1)
    M = CP.matrice_bascule(P, float(pl.get('inclinaison', 0.0) or 0.0), float(pl.get('devers', 0.0) or 0.0))
    return q @ M + P0          # M orthogonale : M⁻¹ = Mᵀ, et (Mᵀ q)ᵀ = qᵀ M


def _ombrage(z, res):
    """Ombrage du relief (lumière du nord-ouest), valeurs 0…1."""
    gy, gx = np.gradient(z, res)
    nx, ny, nz = -gx, gy, np.ones_like(z)
    n = np.sqrt(nx * nx + ny * ny + nz * nz)
    L = np.array([-0.5, 0.6, 0.62]); L = L / np.linalg.norm(L)
    return np.clip((nx * L[0] + ny * L[1] + nz * L[2]) / n, 0, 1)


def decor(dossier_analyse, charger=True):
    """Renvoie le décor LiDAR de l'analyse dans son propre repère, ou {'ok': False, 'raison': …}."""
    pl = CP.lire_placement(dossier_analyse)
    if 'lat' not in pl or 'lon' not in pl:
        return dict(ok=False, raison="tracé pas encore placé sur la carte")
    traj = os.path.join(dossier_analyse, 'viewer', 'data', 'trajectory.json')
    rows = json.load(open(traj, encoding='utf-8'))
    P = np.array([[float(r.get('e', 0)), float(r.get('n', 0)), float(r.get('u', 0))] for r in rows])
    lat, lon = float(pl['lat']), float(pl['lon'])

    dos = os.path.join(dossier_analyse, 'relief')
    mp = os.path.join(dos, 'relief.json')
    m = json.load(open(mp, encoding='utf-8')) if os.path.exists(mp) else None
    if m:
        de = (lon - m['lon']) * RAD * R_TERRE * math.cos(m['lat'] * RAD)
        dn = (lat - m['lat']) * RAD * R_TERRE
        if math.hypot(de, dn) > m['rayon'] * 0.5:            # tracé déplacé loin du relief chargé
            m = None
    if not m:
        if not charger:
            return dict(ok=False, raison="relief pas encore chargé")
        try:
            m = CP.relief(dossier_analyse, lat, lon, 200.0, forcer=os.path.exists(mp))
        except Exception as e:
            return dict(ok=False, raison=str(e)[:200])

    mnt, mns, eau = _lire_grilles(dos, m)
    h, w, res = m['h'], m['w'], float(m['res'])
    J = np.array(m['jac'], float)
    I = np.linalg.inv(J)
    de = (lon - m['lon']) * RAD * R_TERRE * math.cos(m['lat'] * RAD)
    dn = (lat - m['lat']) * RAD * R_TERRE
    Xd, Yd = m['x0'] + J[0, 0] * de + J[0, 1] * dn, m['y0'] + J[1, 0] * de + J[1, 1] * dn
    z_dep = _bilineaire(mnt, (Xd - m['xmin']) / res - 0.5, (m['ymax'] - Yd) / res - 0.5)
    if not math.isfinite(z_dep):
        return dict(ok=False, raison="le départ est hors du relief chargé")

    def enu(rows_i, cols_j):
        X = m['xmin'] + (cols_j + 0.5) * res - m['x0']
        Y = m['ymax'] - (rows_i + 0.5) * res - m['y0']
        return I[0, 0] * X + I[0, 1] * Y - de, I[1, 0] * X + I[1, 1] * Y - dn

    # --- sol : maillage régulier, ombré
    ri = np.arange(0, h, PAS_SOL); cj = np.arange(0, w, PAS_SOL)
    RR, CC = np.meshgrid(ri, cj, indexing='ij')
    E, N = enu(RR.astype(float), CC.astype(float))
    zs = mnt[RR, CC].astype(float)
    sol = _vers_analyse(E.ravel(), N.ravel(), zs.ravel() - z_dep, P, pl)
    omb = _ombrage(mnt.astype(float), res)[RR, CC]
    gris = 0.10 + 0.20 * omb
    col = np.stack([gris * 0.96, gris * 0.99, gris * 1.06], axis=-1)
    o = eau[RR, CC] > 0
    col[o] = (0.11, 0.18, 0.25)
    col_sol = np.clip(col.reshape(-1, 3) * 255, 0, 255).astype(int)

    # --- au-dessus du sol : nuage de points (arbres, bâtiments), légèrement dispersé pour casser la grille
    haut = (mns - mnt).astype(float)
    pr, pc = np.nonzero(haut > 1.5)
    if len(pr) > MAX_POINTS:
        k = np.random.default_rng(7).choice(len(pr), MAX_POINTS, replace=False)
        pr, pc = pr[k], pc[k]
    rng = np.random.default_rng(11)
    jr, jc = rng.uniform(-0.45, 0.45, len(pr)), rng.uniform(-0.45, 0.45, len(pr))
    E2, N2 = enu(pr + jr, pc + jc)
    hp = haut[pr, pc]
    z2 = mns[pr, pc].astype(float) - rng.uniform(0, 0.25, len(pr)) * np.minimum(hp, 6)
    pts = _vers_analyse(E2, N2, z2 - z_dep, P, pl)
    t = np.clip((hp - 1.5) / 18.0, 0, 1)[:, None]
    bas, hautc = np.array([0.30, 0.40, 0.33]), np.array([0.66, 0.74, 0.64])
    col_pts = np.clip((bas * (1 - t) + hautc * t) * 255, 0, 255).astype(int)

    r3 = lambda a: np.round(a, 3).ravel().tolist()
    return dict(ok=True,
                source=m.get('source', 'LiDAR HD © IGN'),
                placement=dict(echelle=float(pl.get('echelle', 1.0)), cap=float(pl.get('cap', 0.0)), lat=lat, lon=lon),
                sol=dict(nl=len(ri), nc=len(cj), pos=r3(sol), col=col_sol.ravel().tolist()),
                pts=dict(n=int(len(pts)), pos=r3(pts), col=col_pts.ravel().tolist()))
