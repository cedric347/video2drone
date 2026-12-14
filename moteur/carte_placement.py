#!/usr/bin/env python3
"""
carte_placement.py — placement du tracé sur une carte réelle.

Le tracé analysé est posé à l'endroit voulu (point de départ), tourné (orientation), agrandi (taille)
et basculé (inclinaison) avant le calcul de la mission Litchi. La page web/carte.html fait les mêmes
calculs pour l'aperçu ; ce module sert au serveur (mission optimisée) et en ligne de commande.

  Inclinaison avant/arrière : relève (+) ou abaisse (−) l'avant du tracé, c'est-à-dire la direction
  qui va du départ vers le point du tracé le plus éloigné (vu de dessus).
  Inclinaison gauche/droite : relève (+) le côté droit du tracé (dans ce même sens), abaisse le gauche.
  La bascule se fait autour de la première position de la caméra, et la caméra bascule avec le tracé :
  elle continue de viser les mêmes choses de la scène.

Ordre des opérations (identique dans la page) : inclinaison → taille → orientation → position.

Usage
  python carte_placement.py trajectory.json --lat 43.61 --lon 3.87 --echelle 3 --cap 40 --inclinaison 8 --out tracé.kml
"""
import argparse
import json
import math
import os

import numpy as np

R_TERRE = 6378137.0


def axe_principal(P):
    """Direction horizontale (est, nord) du départ vers le point le plus éloigné, vu de dessus."""
    d = np.asarray(P, float)[:, :2] - np.asarray(P, float)[0, :2]
    r = np.hypot(d[:, 0], d[:, 1])
    k = int(np.argmax(r))
    if r[k] < 1e-6:
        return np.array([0.0, 1.0])
    return d[k] / r[k]


def _rotation(axe, angle_deg):
    """Matrice de rotation d'angle `angle_deg` autour de `axe` (règle de la main droite)."""
    k = np.asarray(axe, float)
    k = k / np.linalg.norm(k)
    a = math.radians(angle_deg)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def matrice_bascule(P, inclinaison=0.0, devers=0.0):
    a = axe_principal(P)
    avant = np.array([a[0], a[1], 0.0])
    droite = np.array([a[1], -a[0], 0.0])
    # autour de l'axe « droite », un angle positif relève l'avant ; autour de l'axe « avant »,
    # un angle négatif relève le côté droit
    return _rotation(avant, -devers) @ _rotation(droite, inclinaison)


def basculer(P, cap, nacelle, roulis, inclinaison=0.0, devers=0.0):
    """Positions (n, 3) et angles caméra (degrés) après la bascule. Renvoie (P, cap, nacelle, roulis)."""
    P = np.asarray(P, float)
    cap, nacelle, roulis = (np.asarray(x, float) for x in (cap, nacelle, roulis))
    if abs(inclinaison) < 1e-9 and abs(devers) < 1e-9:
        return P.copy(), cap.copy(), nacelle.copy(), roulis.copy()
    M = matrice_bascule(P, inclinaison, devers)
    Q = (P - P[0]) @ M.T + P[0]
    h, p, r = np.radians(cap), np.radians(nacelle), np.radians(roulis)
    f = np.stack([np.sin(h) * np.cos(p), np.cos(h) * np.cos(p), np.sin(p)], axis=1)
    d0 = np.stack([np.cos(h), -np.sin(h), np.zeros_like(h)], axis=1)          # droite sans roulis
    u0 = np.cross(d0, f)                                                         # haut de l'image
    d = np.cos(r)[:, None] * d0 + np.sin(r)[:, None] * u0
    f2, d2 = f @ M.T, d @ M.T
    horiz = np.hypot(f2[:, 0], f2[:, 1])
    cap2 = np.where(horiz > 1e-3, np.degrees(np.arctan2(f2[:, 0], f2[:, 1])), cap)
    cap2 = cap + (cap2 - cap + 180.0) % 360.0 - 180.0                            # reste continu
    nac2 = np.degrees(np.arcsin(np.clip(f2[:, 2], -1, 1)))
    rou2 = np.degrees(np.arcsin(np.clip(d2[:, 2], -1, 1)))
    return Q, cap2, nac2, rou2


def incliner(traj, inclinaison=0.0, devers=0.0):
    """Même bascule sur une Trajectoire de litchi_mission (copie)."""
    if abs(inclinaison) < 1e-9 and abs(devers) < 1e-9:
        return traj
    P, cap, nac, rou = basculer(traj.P, traj.cap, traj.nacelle, traj.roulis, inclinaison, devers)
    return traj.copie(P=P, cap=cap, nacelle=nac, roulis=rou)


def placer_complet(P, cap, nacelle, roulis, echelle=1.0, orientation=0.0, inclinaison=0.0, devers=0.0, hauteur=0.0):
    """Bascule, puis taille autour du sol sous le départ, puis orientation (comme litchi_mission.placer)."""
    Q, c, n, r = basculer(P, cap, nacelle, roulis, inclinaison, devers)
    o = np.array([Q[0, 0], Q[0, 1], 0.0])
    Q = (Q - o) * echelle
    th = math.radians(orientation)
    x = Q[:, 0] * math.cos(th) + Q[:, 1] * math.sin(th)
    y = -Q[:, 0] * math.sin(th) + Q[:, 1] * math.cos(th)
    return np.c_[x, y, Q[:, 2] + hauteur], c + orientation, n, r


def vers_latlon(e, n, lat0, lon0):
    lat = lat0 + np.degrees(np.asarray(n) / R_TERRE)
    lon = lon0 + np.degrees(np.asarray(e) / (R_TERRE * math.cos(math.radians(lat0))))
    return lat, lon


def lire_placement(dossier_analyse):
    p = os.path.join(dossier_analyse, 'placement.json')
    return json.load(open(p, encoding='utf-8')) if os.path.exists(p) else {}


CLES = dict(lat=float, lon=float, echelle=float, cap=float, inclinaison=float, devers=float, altmin=float,
            fond=str, decor=bool, visee=bool, rendu=str, hauteur=float, camfilm=bool)


def ecrire_placement(dossier_analyse, q):
    """Garde seulement les réglages connus, bornés à des valeurs raisonnables."""
    d = {}
    for k, typ in CLES.items():
        if k in q and q[k] is not None:
            d[k] = typ(q[k])
    if 'lat' in d and not -90 <= d['lat'] <= 90 or 'lon' in d and not -180 <= d['lon'] <= 180:
        raise ValueError("coordonnées hors limites")
    for k, (a, b) in dict(echelle=(0.01, 100), inclinaison=(-60, 60), devers=(-60, 60), altmin=(0, 120), hauteur=(-100, 300)).items():
        if k in d:
            d[k] = min(max(d[k], a), b)
    for k in ('fond', 'rendu'):
        if k in d:
            d[k] = d[k][:20]
    json.dump(d, open(os.path.join(dossier_analyse, 'placement.json'), 'w', encoding='utf-8'), ensure_ascii=False)
    return d


# ---------------------------------------------------------------------------
# Relief réel : LiDAR HD de l'IGN (licence Etalab 2.0), France seulement
# ---------------------------------------------------------------------------
_A, _F = 6378137.0, 1 / 298.257222101                       # GRS80 (RGF93)
_E = math.sqrt(2 * _F - _F * _F)


def _m(p):
    return math.cos(p) / math.sqrt(1 - (_E * math.sin(p)) ** 2)


def _t(p):
    return math.tan(math.pi / 4 - p / 2) / ((1 - _E * math.sin(p)) / (1 + _E * math.sin(p))) ** (_E / 2)


_P1, _P2, _P0 = math.radians(44), math.radians(49), math.radians(46.5)
_N = (math.log(_m(_P1)) - math.log(_m(_P2))) / (math.log(_t(_P1)) - math.log(_t(_P2)))
_FF = _m(_P1) / (_N * _t(_P1) ** _N)
_RHO0 = _A * _FF * _t(_P0) ** _N


def vers_l93(lat, lon):
    """Latitude/longitude (RGF93 ≈ WGS84) → Lambert-93 (EPSG:2154), en mètres."""
    rho = _A * _FF * _t(math.radians(lat)) ** _N
    th = _N * math.radians(lon - 3.0)
    return 700000 + rho * math.sin(th), 6600000 + _RHO0 - rho * math.cos(th)


def depuis_l93(x, y):
    dx, dy = x - 700000, _RHO0 - (y - 6600000)
    rho = math.copysign(math.hypot(dx, dy), _N)
    tt = (rho / (_A * _FF)) ** (1 / _N)
    lon = math.degrees(math.atan2(dx, dy) / _N) + 3.0
    p = math.pi / 2 - 2 * math.atan(tt)
    for _ in range(8):
        p = math.pi / 2 - 2 * math.atan(tt * ((1 - _E * math.sin(p)) / (1 + _E * math.sin(p))) ** (_E / 2))
    return math.degrees(p), lon


def _vers_l93_local(lat0, lon0):
    """Matrice 2×2 qui passe d'un déplacement (est, nord) en mètres à un déplacement en Lambert-93 autour du départ."""
    x0, y0 = vers_l93(lat0, lon0)
    d = 10.0
    la, lo = lat0, lon0 + math.degrees(d / (R_TERRE * math.cos(math.radians(lat0))))
    xe, ye = vers_l93(la, lo)
    xn, yn = vers_l93(lat0 + math.degrees(d / R_TERRE), lon0)
    return [[(xe - x0) / d, (xn - x0) / d], [(ye - y0) / d, (yn - y0) / d]]


WFS_DALLES = ('https://data.geopf.fr/wfs/ows?SERVICE=WFS&VERSION=2.0.0&REQUEST=GetFeature'
              '&typename=IGNF_LIDAR-HD_METADONNEE:metadata&outputFormat=json&count=20&BBOX={},{},{},{},CRS:84')
WMS_ALTI = ('https://data.geopf.fr/wms-r?SERVICE=WMS&VERSION=1.3.0&REQUEST=GetMap&LAYERS=IGNF_LIDAR-HD_{}_ELEVATION.'
            'ELEVATIONGRIDCOVERAGE.LAMB93&STYLES=&CRS=EPSG:2154&BBOX={},{},{},{}&WIDTH={}&HEIGHT={}&FORMAT=image/x-bil;bits=32')


def _lire(url, timeout=60):
    import urllib.request
    req = urllib.request.Request(url, headers={'User-Agent': 'video2drone/3.4 (usage personnel)'})
    return urllib.request.urlopen(req, timeout=timeout).read()


def _grille(nom, xmin, ymin, xmax, ymax, w, h):
    data = _lire(WMS_ALTI.format(nom, xmin, ymin, xmax, ymax, w, h))
    if len(data) != 4 * w * h:
        raise RuntimeError(f"réponse inattendue de l'IGN pour le {nom} : {data[:200].decode('utf-8', 'replace')}")
    g = np.frombuffer(data, '<f4').astype(np.float32).reshape(h, w).copy()
    g[(g < -500) | (g > 5000)] = np.nan                     # pas de donnée (zone interdite, bord de dalle…)
    return g


def _boucher(g):
    """Remplit les trous par la moyenne des voisins, de proche en proche."""
    g = g.copy()
    for _ in range(200):
        m = np.isnan(g)
        if not m.any():
            break
        p = np.pad(g, 1, mode='edge')
        v = np.stack([p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]])
        n = np.sum(~np.isnan(v), axis=0)
        s = np.nansum(v, axis=0)
        ok = m & (n > 0)
        g[ok] = s[ok] / n[ok]
    return g


WFS_EAU = ('https://data.geopf.fr/wfs/ows?SERVICE=WFS&VERSION=2.0.0&REQUEST=GetFeature'
           '&typename=BDTOPO_V3:surface_hydrographique&outputFormat=json&count=500&BBOX={},{},{},{},CRS:84')


def _eau(xmin, ymin, xmax, ymax, w, h, res, lo0, la0, lo1, la1):
    """Masque des surfaces d'eau (BD TOPO de l'IGN) sur la grille du relief : le laser ne voit pas bien l'eau."""
    feats = json.loads(_lire(WFS_EAU.format(lo0, la0, lo1, la1), 30)).get('features', [])
    m = np.zeros((h, w), np.uint8)
    ys = ymax - (np.arange(h) + 0.5) * res
    for f in feats:
        g = f.get('geometry') or {}
        polys = g.get('coordinates', []) if g.get('type') == 'MultiPolygon' else [g.get('coordinates', [])] if g.get('type') == 'Polygon' else []
        for poly in polys:
            E = []
            for ring in poly:
                pts = np.array([vers_l93(q[1], q[0]) for q in ring], float)
                if len(pts) >= 3:
                    E.append(np.c_[pts, np.roll(pts, -1, axis=0)])
            if not E:
                continue
            E = np.vstack(E)
            y0, y1 = min(E[:, 1].min(), E[:, 3].min()), max(E[:, 1].max(), E[:, 3].max())
            for r in np.nonzero((ys >= y0) & (ys <= y1))[0]:
                y = ys[r]
                s = ((E[:, 1] <= y) & (E[:, 3] > y)) | ((E[:, 3] <= y) & (E[:, 1] > y))
                if not s.any():
                    continue
                e = E[s]
                xs = np.sort(e[:, 0] + (y - e[:, 1]) * (e[:, 2] - e[:, 0]) / (e[:, 3] - e[:, 1]))
                for x1, x2 in zip(xs[0::2], xs[1::2]):
                    c1, c2 = int(math.ceil((x1 - xmin) / res - 0.5)), int(math.floor((x2 - xmin) / res - 0.5))
                    if c2 >= 0 and c1 < w:
                        m[r, max(c1, 0):min(c2, w - 1) + 1] = 1
    return m


def relief(dossier_analyse, lat, lon, rayon=250.0, forcer=False):
    """Modèles de terrain (MNT : le sol) et de surface (MNS : sol + arbres + bâtiments) du LiDAR HD autour du départ,
    à 1 m (2 m au-delà de 300 m de rayon), gardés dans <analyse>/relief/. Renvoie les métadonnées."""
    rayon = float(min(max(rayon, 80.0), 600.0))
    res = 1.0 if rayon <= 300 else 2.0
    x0, y0 = vers_l93(lat, lon)
    cx, cy = round(x0 / res) * res, round(y0 / res) * res
    R = math.ceil(rayon / res) * res
    dos = os.path.join(dossier_analyse, 'relief')
    mp = os.path.join(dos, 'relief.json')
    if not forcer and os.path.exists(mp):
        m = json.load(open(mp, encoding='utf-8'))
        if (abs(m['lat'] - lat) < 1e-7 and abs(m['lon'] - lon) < 1e-7 and m['rayon'] >= rayon - 1e-6
                and os.path.exists(os.path.join(dos, 'eau.u8'))):
            return m
    xmin, xmax, ymin, ymax = cx - R, cx + R, cy - R, cy + R
    w = h = int(round(2 * R / res))
    coins = [depuis_l93(x, y) for x, y in ((xmin, ymin), (xmax, ymin), (xmin, ymax), (xmax, ymax))]
    la, lo = [c[0] for c in coins], [c[1] for c in coins]
    feats = json.loads(_lire(WFS_DALLES.format(min(lo), min(la), max(lo), max(la)), 30)).get('features', [])
    dalles = []
    for f in feats:
        p = f.get('properties', {})
        url = (p.get('url_npl') or '').replace('http://', 'https://', 1)
        if url:
            dalles.append(dict(nom=os.path.basename(url).split('_PTS')[0], url=url, date=p.get('date_fin_acquisition') or p.get('date_edition')))
    if not dalles:
        raise ValueError("pas de LiDAR HD publié à cet endroit (hors de France, pas encore diffusé, ou zone interdite)")
    mnt = _grille('MNT', xmin, ymin, xmax, ymax, w, h)
    mns = _grille('MNS', xmin, ymin, xmax, ymax, w, h)
    if np.isnan(mnt).all():
        raise ValueError("le LiDAR HD ne couvre pas encore cet endroit")
    mnt = _boucher(mnt)
    mns = np.where(np.isnan(mns), mnt, mns)
    mns = np.maximum(mns, mnt)
    c, r = (x0 - xmin) / res - 0.5, (ymax - y0) / res - 0.5
    i, j = int(min(max(r, 0), h - 1)), int(min(max(c, 0), w - 1))
    z0 = float(mnt[i, j])
    os.makedirs(dos, exist_ok=True)
    mnt.astype('<f4').tofile(os.path.join(dos, 'mnt.f32'))
    mns.astype('<f4').tofile(os.path.join(dos, 'mns.f32'))
    try:
        eau = _eau(xmin, ymin, xmax, ymax, w, h, res, min(lo), min(la), max(lo), max(la))
    except Exception:
        eau = np.zeros((h, w), np.uint8)
    eau.tofile(os.path.join(dos, 'eau.u8'))
    m = dict(lat=lat, lon=lon, rayon=rayon, res=res, w=w, h=h, xmin=xmin, ymax=ymax, x0=x0, y0=y0, z0=round(z0, 2),
             jac=_vers_l93_local(lat, lon), dalles=dalles, sol=[round(float(np.nanmin(mnt)), 1), round(float(np.nanmax(mnt)), 1)],
             surface_max=round(float(np.nanmax(mns)), 1), eau=int(eau.sum()), source="LiDAR HD © IGN, licence Etalab 2.0 ; eau : BD TOPO © IGN")
    json.dump(m, open(mp, 'w', encoding='utf-8'), ensure_ascii=False)
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('trajectoire', help="trajectory.json de la visionneuse")
    ap.add_argument('--lat', type=float, required=True)
    ap.add_argument('--lon', type=float, required=True)
    ap.add_argument('--echelle', type=float, default=1.0)
    ap.add_argument('--cap', type=float, default=0.0)
    ap.add_argument('--inclinaison', type=float, default=0.0)
    ap.add_argument('--devers', type=float, default=0.0)
    ap.add_argument('--out', default='trace.kml')
    a = ap.parse_args()
    rows = json.load(open(a.trajectoire, encoding='utf-8'))
    g = lambda k: np.array([r.get(k, 0.0) for r in rows], float)
    P, *_ = placer_complet(np.c_[g('e'), g('n'), g('u')], g('heading'), g('pitch'), g('roll'),
                           a.echelle, a.cap, a.inclinaison, a.devers)
    lat, lon = vers_latlon(P[:, 0], P[:, 1], a.lat, a.lon)
    coords = " ".join(f"{lo:.8f},{la:.8f},{max(z, 0):.2f}" for la, lo, z in zip(lat, lon, P[:, 2]))
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n<kml xmlns="http://www.opengis.net/kml/2.2"><Document>'
                '<Placemark><name>Tracé</name><LineString><altitudeMode>relativeToGround</altitudeMode>'
                f'<coordinates>{coords}</coordinates></LineString></Placemark></Document></kml>\n')
    print(f"{len(P)} points, altitude {P[:, 2].min():.1f}–{P[:, 2].max():.1f} m → {a.out}")


if __name__ == '__main__':
    main()
