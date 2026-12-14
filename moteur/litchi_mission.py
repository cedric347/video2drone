#!/usr/bin/env python3
"""
litchi_mission.py — d'une trajectoire caméra (tirée d'une vidéo) à une mission Litchi fidèle,
avec une mesure de fidélité calculée AVANT de voler.

  1. Simulateur : ce que le drone fera réellement avec un CSV Litchi (virages courbes, cap et
     nacelle interpolés d'un waypoint à l'autre, vitesse par segment, accélérations, limites du
     DJI Mini 3).
  2. Score : écart de position, de visée (cap + nacelle) et de rythme entre le vol simulé et le
     mouvement d'origine.
  3. Planificateur : place les waypoints là où le mouvement change, ajoute des points d'élan,
     compense la coupe des virages et ajuste les vitesses, jusqu'à passer sous les tolérances
     (99 waypoints au maximum).

Usage
  python litchi_mission.py trajectoire.json --lat 43.6108 --lon 3.8767 --echelle 2 --cap 0 --out mission/
  python litchi_mission.py trajectoire.json --lat ... --lon ... --simuler une_mission.csv --out test/
      (note un CSV existant ; --lat/--lon/--echelle/--cap/--temps doivent être ceux de sa création)

Entrées : trajectoire.json de drone_path.py, trajectory.json de la visionneuse (liste de
{t,e,n,u,heading,pitch,roll}), ou un CSV avec des colonnes temps / est / nord / hauteur / cap /
inclinaison (noms français ou anglais, ou latitude / longitude).
Repère : est, nord, hauteur au-dessus du point de décollage (m) ; cap en degrés depuis le nord,
sens horaire ; inclinaison positive vers le haut.

Dans Litchi après import : Heading Mode = Custom (Waypoint Defined), Path Mode = Curved Turns,
Rotation Direction = Managed (ou Manual : rotationdir = sens vers le suivant, 1 horaire / 0 anti-horaire, vérifié dans Litchi Hub).

Les comportements marqués « hypothèse » dans Drone sont à caler sur un premier vol.
Dépendances : numpy (+ matplotlib pour l'aperçu).
"""
import argparse
import csv
import json
import math
import os
import re
from dataclasses import asdict, dataclass

import numpy as np

# ---------------------------------------------------------------------------
# Paramètres
# ---------------------------------------------------------------------------


@dataclass
class Drone:
    """Limites du DJI Mini 3 (fiche DJI) et comportement de Litchi (hypothèses à caler)."""
    v_max: float = 15.0          # m/s : vitesse max d'une mission Litchi
    v_min: float = 0.2           # m/s : vitesse de segment la plus lente utilisée — hypothèse
    v_montee: float = 5.0        # m/s : Mini 3
    v_descente: float = 3.5      # m/s : Mini 3
    nacelle_min: float = -90.0   # ° : Mini 3
    nacelle_max: float = 60.0    # ° : Mini 3 (certaines versions de Litchi plafonnent à 0° en interpolé)
    vit_nacelle: float = 100.0   # °/s : Mini 3
    vit_cap: float = 90.0        # °/s : hypothèse
    a_long: float = 2.5          # m/s² : accélération / freinage — hypothèse
    a_lat: float = 2.5           # m/s² : accélération latérale en virage — hypothèse
    anticipe_vitesse: bool = False   # hypothèse : le changement de vitesse commence au waypoint
    rotation: str = 'auto'       # 'auto' = Managed (plus court) ; 'manuel' = colonne rotationdir
    ds: float = 0.05             # pas de simulation (m)


@dataclass
class Tolerances:
    position: float = 0.30       # m
    visee: float = 1.5           # ° (direction de la caméra : cap + inclinaison)
    rythme: float = 0.20         # s


LITCHI_HEADER = ("latitude,longitude,altitude(m),heading(deg),curvesize(m),rotationdir,gimbalmode,"
                 "gimbalpitchangle," + ",".join(f"actiontype{i},actionparam{i}" for i in range(1, 16)) +
                 ",altitudemode,speed(m/s),poi_latitude,poi_longitude,poi_altitude(m),poi_altitudemode,"
                 "photo_timeinterval,photo_distinterval")
R_TERRE = 6378137.0
D_MIN_LITCHI = 0.6               # m : distance minimale entre deux waypoints (Litchi)

# ---------------------------------------------------------------------------
# Outils
# ---------------------------------------------------------------------------


def wrap180(a):
    return (np.asarray(a, float) + 180.0) % 360.0 - 180.0


def direction_visee(cap, nacelle):
    h, p = np.radians(cap), np.radians(nacelle)
    return np.stack([np.sin(h) * np.cos(p), np.cos(h) * np.cos(p), np.sin(p)], axis=-1)


def angle_entre(a, b):
    c = np.sum(a * b, axis=-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-12)
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def suivre_avec_limite(x, t, vmax):
    """Angle réellement atteint quand la consigne x(t) est suivie à vitesse angulaire bornée."""
    y = np.empty_like(x)
    y[0] = x[0]
    dt = np.diff(t, prepend=t[0])
    for i in range(1, len(x)):
        pas = vmax * dt[i]
        y[i] = y[i - 1] + min(max(x[i] - y[i - 1], -pas), pas)
    return y


def lisser(x, n):
    """Moyenne glissante centrée (n impair), bords conservés."""
    if n < 3 or len(x) < n:
        return np.asarray(x, float)
    k = np.ones(n) / n
    pad = n // 2
    xp = np.pad(np.asarray(x, float), (pad, pad), mode='edge')
    return np.convolve(xp, k, mode='valid')


def enu_vers_latlon(e, n, lat0, lon0):
    lat = lat0 + np.degrees(n / R_TERRE)
    lon = lon0 + np.degrees(e / (R_TERRE * math.cos(math.radians(lat0))))
    return lat, lon


def latlon_vers_enu(lat, lon, lat0, lon0):
    n = np.radians(np.asarray(lat) - lat0) * R_TERRE
    e = np.radians(np.asarray(lon) - lon0) * R_TERRE * math.cos(math.radians(lat0))
    return e, n

# ---------------------------------------------------------------------------
# Trajectoire
# ---------------------------------------------------------------------------


class Trajectoire:
    def __init__(self, t, P, cap, nacelle, roulis=None, nom=''):
        self.t = np.asarray(t, float)
        self.P = np.asarray(P, float).reshape(-1, 3)
        self.cap = np.degrees(np.unwrap(np.radians(np.asarray(cap, float))))
        self.nacelle = np.asarray(nacelle, float)
        self.roulis = np.zeros(len(self.t)) if roulis is None else np.asarray(roulis, float)
        self.nom = nom
        self.s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(self.P, axis=0), axis=1))])

    def __len__(self):
        return len(self.t)

    def copie(self, **kw):
        d = dict(t=self.t, P=self.P, cap=self.cap, nacelle=self.nacelle, roulis=self.roulis, nom=self.nom)
        d.update(kw)
        return Trajectoire(**d)


_SYN = {
    't': ['t', 'temps', 'time', 'times', 'timestamp'],
    'x': ['e', 'x', 'est', 'east'],
    'y': ['n', 'y', 'nord', 'north'],
    'z': ['u', 'z', 'h', 'hauteur', 'alt', 'altitude', 'up', 'height'],
    'cap': ['heading', 'cap', 'yaw', 'lacet'],
    'nac': ['pitch', 'nacelle', 'tangage', 'gimbal', 'gimbalpitch', 'inclinaison', 'tilt'],
    'roulis': ['roll', 'roulis'],
    'lat': ['lat', 'latitude'],
    'lon': ['lon', 'lng', 'longitude'],
}


def _cle(nom):
    return re.sub(r'\(.*?\)|[^a-z]', '', nom.lower())


def charger_trajectoire(chemin):
    nom = os.path.splitext(os.path.basename(chemin))[0]
    if chemin.lower().endswith('.json'):
        d = json.load(open(chemin, encoding='utf-8'))
        if isinstance(d, list):
            g = lambda k, dft=0.0: [r.get(k, dft) for r in d]
            return Trajectoire(g('t'), np.c_[g('e'), g('n'), g('u')], g('heading'), g('pitch'), g('roll'), nom)
        if 'pos' in d:
            return Trajectoire(d['t'], d['pos'], d['heading'], d['pitch'], d.get('roll'), nom)
        raise ValueError("JSON non reconnu (attendu : sortie de drone_path.py ou de la visionneuse)")
    with open(chemin, newline='', encoding='utf-8-sig') as f:
        rows = list(csv.reader(f, delimiter=';' if ';' in f.readline() else ','))
    head = [_cle(h) for h in rows[0]]
    col = {}
    for k, syn in _SYN.items():
        for i, h in enumerate(head):
            if h in syn and k not in col:
                col[k] = i
    data = np.array([[float(x) if x.strip() else np.nan for x in r] for r in rows[1:] if r], float)
    if 'x' not in col and 'lat' in col:
        e, n = latlon_vers_enu(data[:, col['lat']], data[:, col['lon']], data[0, col['lat']], data[0, col['lon']])
    else:
        e, n = data[:, col['x']], data[:, col['y']]
    need = [k for k in ('t', 'z', 'cap', 'nac') if k not in col]
    if need:
        raise ValueError(f"colonnes introuvables dans {chemin} : {need} (en-tête : {rows[0]})")
    rou = data[:, col['roulis']] if 'roulis' in col else None
    return Trajectoire(data[:, col['t']], np.c_[e, n, data[:, col['z']]], data[:, col['cap']], data[:, col['nac']], rou, nom)


def placer(traj, echelle=1.0, cap=0.0, temps=1.0):
    """Agrandit autour du point de départ (au sol), tourne de `cap` degrés, ralentit de `temps`."""
    o = np.array([traj.P[0, 0], traj.P[0, 1], 0.0])
    P = (traj.P - o) * echelle
    th = math.radians(cap)
    x = P[:, 0] * math.cos(th) + P[:, 1] * math.sin(th)
    y = -P[:, 0] * math.sin(th) + P[:, 1] * math.cos(th)
    return traj.copie(t=(traj.t - traj.t[0]) * temps, P=np.c_[x, y, P[:, 2]], cap=traj.cap + cap)

# ---------------------------------------------------------------------------
# Diagnostic : ce que le drone ne peut pas faire
# ---------------------------------------------------------------------------


def _derivee(x, t, n_lisse):
    return np.gradient(lisser(x, n_lisse), t)


def fenetres_sur_place(traj):
    """Fenêtres de 1 s où la caméra tourne de plus de 8° en se déplaçant de moins de 0,6 m."""
    t = traj.t
    fps = (len(t) - 1) / max(t[-1] - t[0], 1e-6)
    w = max(2, int(round(fps * 1.0)))
    res = []
    for i in range(0, len(t) - w, max(1, w // 4)):
        dep = np.linalg.norm(traj.P[i + w] - traj.P[i])
        rot = angle_entre(direction_visee(traj.cap[i], traj.nacelle[i]), direction_visee(traj.cap[i + w], traj.nacelle[i + w]))
        if dep < D_MIN_LITCHI and rot > 8:
            res.append((float(t[i]), float(t[i + w])))
    return res


def diagnostiquer(traj, drone, alt_min=2.0):
    """Mesure ce qui dépasse les limites du drone. Renvoie (alertes, facteur_temps_mini)."""
    t = traj.t
    fps = (len(t) - 1) / max(t[-1] - t[0], 1e-6)
    n = max(3, int(round(fps * 0.8)) | 1)
    vx, vy, vz = (_derivee(traj.P[:, i], t, n) for i in range(3))
    v = np.sqrt(vx ** 2 + vy ** 2 + vz ** 2)
    acc = np.abs(_derivee(v, t, n))
    vcap = np.abs(_derivee(traj.cap, t, n))
    vnac = np.abs(_derivee(traj.nacelle, t, n))
    q = lambda x: float(np.percentile(x, 95)) if len(x) else 0.0
    m = dict(vitesse=q(v), montee=q(np.maximum(vz, 0)), descente=q(np.maximum(-vz, 0)), acceleration=q(acc),
             vit_cap=q(vcap), vit_nacelle=q(vnac))
    ratios = {
        'vitesse': m['vitesse'] / drone.v_max,
        'montée': m['montee'] / drone.v_montee,
        'descente': m['descente'] / drone.v_descente,
        'accélération': math.sqrt(m['acceleration'] / drone.a_long),
        'rotation du drone': m['vit_cap'] / drone.vit_cap,
        'vitesse de la nacelle': m['vit_nacelle'] / drone.vit_nacelle,
    }
    facteur = max(1.0, max(ratios.values()) / 0.95)
    al = []
    if facteur > 1.001:
        cause = max(ratios, key=ratios.get)
        al.append(dict(niveau='attention', code='trop_rapide',
                       message=f"Mouvement trop vif pour le drone (limite : {cause}). Le vol doit être "
                               f"{facteur:.2f}× plus lent que la vidéo ; accélère le clip ×{facteur:.2f} au montage."))
    if m['vitesse'] * (1.0 / facteur) > 10.0:
        al.append(dict(niveau='info', code='rapide',
                       message=f"Pointes à {m['vitesse'] / facteur:.0f} m/s : au-delà de 10 m/s, à vérifier au premier vol."))
    if traj.nacelle.min() < drone.nacelle_min - 0.5 or traj.nacelle.max() > drone.nacelle_max + 0.5:
        al.append(dict(niveau='attention', code='nacelle_hors_limites',
                       message=f"Inclinaison de {traj.nacelle.min():.0f}° à {traj.nacelle.max():.0f}° : la nacelle du "
                               f"Mini 3 va de {drone.nacelle_min:.0f}° à +{drone.nacelle_max:.0f}°, les excès seront coupés."))
    if traj.nacelle.max() > 0.5:
        al.append(dict(niveau='info', code='nacelle_vers_le_haut',
                       message=f"La caméra regarde vers le haut (jusqu'à +{traj.nacelle.max():.0f}°) : à vérifier au "
                               "premier vol, certaines versions de Litchi bloquent l'inclinaison interpolée à 0°."))
    if np.abs(traj.roulis).max() > 5:
        al.append(dict(niveau='info', code='roulis',
                       message=f"Horizon penché jusqu'à {np.abs(traj.roulis).max():.0f}° : la nacelle reste droite, "
                               "rotation à faire au montage."))
    zmin, zmax = traj.P[:, 2].min(), traj.P[:, 2].max()
    if zmin < alt_min:
        al.append(dict(niveau='attention', code='trop_bas',
                       message=f"Passe à {zmin:.1f} m du sol : relevé à {alt_min:.1f} m (régler --alt-min)."))
    if zmax > 120:
        al.append(dict(niveau='attention', code='trop_haut', message=f"Monte à {zmax:.0f} m : au-delà de la limite de 120 m."))
    sur_place = fenetres_sur_place(traj)
    if sur_place:
        a, b = sur_place[0][0], sur_place[-1][1]
        al.append(dict(niveau='attention', code='rotation_sur_place',
                       message=f"Entre {a:.1f} s et {b:.1f} s la caméra tourne presque sans se déplacer : une mission à "
                               "waypoints ne sait pas le faire en douceur (mouvement étalé sur le trajet voisin)."))
    return al, facteur, m


def cible_atteignable(traj, drone, alt_min=2.0):
    """Ce que le drone peut viser au mieux : inclinaison bornée, vitesses angulaires bornées, altitude min."""
    P = traj.P.copy()
    P[:, 2] = np.maximum(P[:, 2], alt_min)
    nac = np.clip(traj.nacelle, drone.nacelle_min, drone.nacelle_max)
    nac = suivre_avec_limite(nac, traj.t, drone.vit_nacelle)
    cap = suivre_avec_limite(traj.cap, traj.t, drone.vit_cap)
    return traj.copie(P=P, cap=cap, nacelle=nac)

# ---------------------------------------------------------------------------
# Mission et simulateur
# ---------------------------------------------------------------------------


@dataclass
class Mission:
    P: np.ndarray                 # (n, 3) est, nord, hauteur (m)
    cap: np.ndarray               # (n,) degrés, déroulés
    nacelle: np.ndarray           # (n,)
    vitesse: np.ndarray           # (n,) vitesse du segment i -> i+1 (m/s)
    virage: np.ndarray            # (n,) taille du virage (m)
    rotation: np.ndarray          # (n,) 0 = horaire, 1 = anti-horaire (segment i -> i+1)
    i_deb: int = 0                # waypoint où commence le plan (après l'élan)
    i_fin: int = -1               # waypoint où finit le plan (avant la sortie)
    t_cible: np.ndarray = None    # instants visés à chaque waypoint (s)

    def __len__(self):
        return len(self.P)


def _bezier(A, W, B, u):
    u = u[:, None]
    return (1 - u) ** 2 * A + 2 * (1 - u) * u * W + u ** 2 * B


def tailles_virage(P, frac=0.5):
    d = np.linalg.norm(np.diff(P, axis=0), axis=1)
    c = np.zeros(len(P))
    if len(P) > 2:
        c[1:-1] = frac * np.minimum(d[:-1], d[1:])
    return c


def simuler(m, drone=Drone()):
    """Vol simulé d'une mission Litchi en virages courbes. Renvoie un dict d'échantillons denses."""
    W = np.asarray(m.P, float)
    n = len(W)
    seg = np.diff(W, axis=0)
    d = np.maximum(np.linalg.norm(seg, axis=1), 1e-9)
    u = seg / d[:, None]
    c = np.maximum(np.asarray(m.virage, float).copy(), 0.0)
    c[0] = c[-1] = 0.0
    if n > 2:
        c[1:-1] = np.minimum(c[1:-1], 0.5 * np.minimum(d[:-1], d[1:]))   # hypothèse : pas de chevauchement
    # Chemin : chaque segment k va du milieu du virage k au milieu du virage k+1
    morceaux, idx_seg = [], []
    for k in range(n - 1):
        part = []
        if k > 0 and c[k] > 1e-6:
            A, B = W[k] - c[k] * u[k - 1], W[k] + c[k] * u[k]
            part.append(_bezier(A, W[k], B, np.linspace(0.5, 1.0, max(3, int(math.ceil(c[k] / drone.ds))))))
        a, b = W[k] + c[k] * u[k], W[k + 1] - c[k + 1] * u[k]
        nb = max(2, int(math.ceil(np.linalg.norm(b - a) / drone.ds)) + 1)
        part.append(a + np.linspace(0.0, 1.0, nb)[:, None] * (b - a))
        if k + 1 < n - 1 and c[k + 1] > 1e-6:
            A, B = W[k + 1] - c[k + 1] * u[k], W[k + 1] + c[k + 1] * u[k + 1]
            part.append(_bezier(A, W[k + 1], B, np.linspace(0.0, 0.5, max(3, int(math.ceil(c[k + 1] / drone.ds))))))
        part = np.vstack(part)
        garde = np.r_[True, np.linalg.norm(np.diff(part, axis=0), axis=1) > 1e-9]
        part = part[garde]
        if k > 0:
            part = part[1:]
        morceaux.append(part)
        idx_seg.append(np.full(len(part), k))
    X = np.vstack(morceaux)
    K = np.concatenate(idx_seg)
    dsj = np.linalg.norm(np.diff(X, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(dsj)])
    # bornes des segments (abscisse curviligne)
    s_bord = np.zeros(n)
    for k in range(1, n - 1):
        s_bord[k] = s[np.nonzero(K == k - 1)[0][-1]]
    s_bord[-1] = s[-1]
    longueur = np.maximum(s_bord[K + 1] - s_bord[K], 1e-9)
    prog = np.clip((s - s_bord[K]) / longueur, 0.0, 1.0)
    # consignes de cap et de nacelle : interpolées selon l'avancement dans le segment
    cap_wp = np.asarray(m.cap, float)
    dh = np.diff(cap_wp)
    if drone.rotation == 'auto':
        dh = wrap180(dh)
    else:
        r = np.asarray(m.rotation[:-1])
        dpos = dh % 360.0
        dh = np.where(r == 1, dpos, np.where(dpos > 0, dpos - 360.0, 0.0))     # 1 = horaire
    H = cap_wp[0] + np.concatenate([[0.0], np.cumsum(dh)])
    cap_cmd = H[K] + prog * dh[K]
    nac_wp = np.clip(np.asarray(m.nacelle, float), drone.nacelle_min, drone.nacelle_max)
    nac_cmd = nac_wp[K] + prog * (nac_wp[K + 1] - nac_wp[K])
    # vitesse : consigne par segment, limitée en virage, en montée/descente, et par l'accélération
    cible_v = np.asarray(m.vitesse, float)[K]
    N = len(s)
    T = np.zeros((N, 3))
    T[1:-1] = X[2:] - X[:-2]
    T[0], T[-1] = X[1] - X[0], X[-1] - X[-2]
    lt = np.maximum(np.linalg.norm(T, axis=1), 1e-12)
    T /= lt[:, None]
    kappa = np.zeros(N)
    if N > 2:
        kappa[1:-1] = np.linalg.norm(T[2:] - T[:-2], axis=1) / np.maximum(s[2:] - s[:-2], 1e-9)
    kappa = lisser(kappa, 5)
    pente = T[:, 2]
    with np.errstate(divide='ignore'):
        lim = np.minimum.reduce([
            np.full(N, drone.v_max),
            np.sqrt(drone.a_lat / np.maximum(kappa, 1e-9)),
            np.where(pente > 1e-6, drone.v_montee / np.maximum(pente, 1e-6), np.inf),
            np.where(pente < -1e-6, drone.v_descente / np.maximum(-pente, 1e-6), np.inf),
        ])
    if drone.anticipe_vitesse:
        lim = np.minimum(lim, cible_v)
    a2 = 2.0 * drone.a_long
    haut = np.empty(N)
    haut[-1] = 0.0
    for j in range(N - 2, -1, -1):
        haut[j] = min(lim[j], math.sqrt(haut[j + 1] ** 2 + a2 * dsj[j]))
    v = np.empty(N)
    v[0] = 0.0
    for j in range(1, N):
        v2 = v[j - 1] ** 2
        bas_j = math.sqrt(max(v2 - a2 * dsj[j - 1], 0.0))
        haut_j = math.sqrt(v2 + a2 * dsj[j - 1])
        v[j] = min(haut[j], min(max(cible_v[j], bas_j), haut_j))
    dt = 2.0 * dsj / np.maximum(v[1:] + v[:-1], 1e-3)
    t = np.concatenate([[0.0], np.cumsum(dt)])
    cap = suivre_avec_limite(cap_cmd, t, drone.vit_cap)
    nac = suivre_avec_limite(nac_cmd, t, drone.vit_nacelle)
    t_bord = np.interp(s_bord, s, t)
    return dict(s=s, t=t, X=X, K=K, cap_cmd=cap_cmd, nac_cmd=nac_cmd, cap=cap, nacelle=nac, v=v,
                s_bord=s_bord, t_bord=t_bord, virage=c)

# ---------------------------------------------------------------------------
# Score
# ---------------------------------------------------------------------------


def comparer(cible, sim, i_deb, i_fin, tol=Tolerances()):
    """Écarts entre la trajectoire visée et le vol simulé, échantillon par échantillon de la cible."""
    i_fin = i_fin % len(sim['s_bord'])
    sa, sb = sim['s_bord'][i_deb], sim['s_bord'][i_fin]
    ja = int(np.searchsorted(sim['s'], sa - 1e-9))
    jb = int(np.searchsorted(sim['s'], sb + 1e-9, side='right')) - 1
    X, ss = sim['X'][ja:jb + 1], sim['s'][ja:jb + 1]
    O, so = cible.P, cible.s
    L = max(so[-1], 1e-9)
    fen = max(3.0, 0.15 * (sb - sa))
    m = np.zeros(len(O), int)
    prec = 0
    for j in range(len(O)):
        g = sa + so[j] / L * (sb - sa)
        lo = max(int(np.searchsorted(ss, g - fen)), prec)
        hi = max(int(np.searchsorted(ss, g + fen)), lo + 1)
        hi = min(hi, len(ss))
        lo = min(lo, hi - 1)
        dd = np.linalg.norm(X[lo:hi] - O[j], axis=1)
        m[j] = lo + int(np.argmin(dd))
        prec = m[j]
    m += ja
    e_pos = np.linalg.norm(sim['X'][m] - O, axis=1)
    e_vis = angle_entre(direction_visee(cible.cap, cible.nacelle), direction_visee(sim['cap'][m], sim['nacelle'][m]))
    e_cap = np.abs(wrap180(cible.cap - sim['cap'][m]))
    e_nac = np.abs(cible.nacelle - sim['nacelle'][m])
    ts = sim['t'][m] - sim['t'][m[0]]
    e_t_brut = ts - (cible.t - cible.t[0])
    # Un décalage de temps ne se voit que si la caméra bouge : il est compté en entier au-dessus de
    # 1 m/s ou de 10 °/s, proportionnellement en dessous (à l'arrêt, être en avance ne change pas l'image).
    tt = cible.t
    n = max(3, int(round((len(tt) - 1) / max(tt[-1] - tt[0], 1e-6) * 0.5)) | 1)
    v_o = np.abs(np.gradient(lisser(cible.s, n), tt))
    dv = direction_visee(cible.cap, cible.nacelle)
    w_o = np.r_[angle_entre(dv[1:], dv[:-1]), 0.0] / np.maximum(np.r_[np.diff(tt), 1.0], 1e-6)
    poids = np.clip(np.maximum(v_o / 1.0, lisser(w_o, n) / 10.0), 0.0, 1.0)
    # Rythme = combien un passage de 2 s est accéléré ou ralenti. Un décalage constant (départ un peu plus
    # court, par exemple) ne déforme pas le mouvement : il n'est pas compté ici, il est donné à part.
    jm = np.searchsorted(tt, tt - 1.0)
    jp = np.minimum(np.searchsorted(tt, tt + 1.0, side='right') - 1, len(tt) - 1)
    cp = np.concatenate([[0.0], np.cumsum(poids)])
    poids_fen = (cp[jp + 1] - cp[jm]) / np.maximum(jp - jm + 1, 1)
    duree_fen = np.maximum(tt[jp] - tt[jm], 1e-6)
    e_t = (e_t_brut[jp] - e_t_brut[jm]) * poids_fen * np.minimum(2.0 / duree_fen, 4.0)

    def stats(x):
        x = np.abs(x)
        return dict(mediane=round(float(np.median(x)), 3), p95=round(float(np.percentile(x, 95)), 3),
                    max=round(float(x.max()), 3))
    r = dict(position_m=stats(e_pos), visee_deg=stats(e_vis), cap_deg=stats(e_cap), nacelle_deg=stats(e_nac),
             rythme_s=stats(e_t), decalage_total_s=round(float(e_t_brut[-1]), 2), duree_vol_plan_s=round(float(ts[-1]), 2),
             duree_vol_total_s=round(float(sim['t'][-1]), 2))
    norm = max(r['position_m']['max'] / tol.position, r['visee_deg']['max'] / tol.visee,
               r['rythme_s']['max'] / tol.rythme)
    r['verdict'] = 'fidèle' if norm <= 1.0 else ('proche' if norm <= 2.0 else 'à reprendre')
    r['ecart_normalise_max'] = round(float(norm), 2)
    return r, dict(m=m, e_pos=e_pos, e_vis=e_vis, e_t=e_t, t_sim=ts)

# ---------------------------------------------------------------------------
# Construction des missions
# ---------------------------------------------------------------------------


def _vitesse_locale(cible, j, cote):
    """Vitesse (m/s) au début (cote=0) ou à la fin (cote=-1) du plan, sur ~0,3 s."""
    t = cible.t
    if cote == 0:
        k = max(1, int(np.searchsorted(t, t[0] + 0.3)))
        return (cible.s[k] - cible.s[0]) / max(t[k] - t[0], 1e-6)
    k = min(len(t) - 2, int(np.searchsorted(t, t[-1] - 0.3)))
    return (cible.s[-1] - cible.s[k]) / max(t[-1] - t[k], 1e-6)


def _tangente(cible, cote):
    s = cible.s
    if cote == 0:
        k = max(1, int(np.searchsorted(s, min(1.0, 0.1 * s[-1]))))
        d = cible.P[k] - cible.P[0]
    else:
        k = min(len(s) - 2, int(np.searchsorted(s, s[-1] - min(1.0, 0.1 * s[-1]))))
        d = cible.P[-1] - cible.P[k]
    nd = np.linalg.norm(d)
    return d / nd if nd > 1e-9 else np.array([0.0, 1.0, 0.0])


def construire_mission(cible, idx, drone, elan=True, frac_virage=0.5, compenser=True, iters_vitesse=4,
                       alt_min=2.0):
    """Waypoints aux échantillons `idx` de la cible, + points d'élan, coupe des virages compensée,
    vitesses ajustées pour respecter le minutage."""
    idx = np.asarray(sorted(set(int(i) for i in idx)))
    O = cible.P[idx].copy()
    cap, nac, tt = cible.cap[idx].copy(), cible.nacelle[idx].copy(), cible.t[idx].copy()
    pre = post = 0
    v0, v1 = _vitesse_locale(cible, 0, 0), _vitesse_locale(cible, 0, -1)
    if elan and v0 > 0.2:
        dl = 1.3 * v0 ** 2 / (2 * drone.a_long) + 1.0
        pe = cible.P[0] - dl * _tangente(cible, 0)
        pe[2] = max(pe[2], alt_min)
        O = np.vstack([pe, O]); cap = np.r_[cap[0], cap]; nac = np.r_[nac[0], nac]; tt = np.r_[np.nan, tt]
        pre = 1
    if elan and v1 > 0.2:
        dl = 1.3 * v1 ** 2 / (2 * drone.a_long) + 1.0
        pe = cible.P[-1] + dl * _tangente(cible, -1)
        pe[2] = max(pe[2], alt_min)
        O = np.vstack([O, pe]); cap = np.r_[cap, cap[-1]]; nac = np.r_[nac, nac[-1]]; tt = np.r_[tt, np.nan]
        post = 1
    n = len(O)
    i_deb, i_fin = pre, n - 1 - post
    W = O.copy()
    plan = np.zeros(n, bool)
    plan[i_deb:i_fin + 1] = True
    # compensation de la coupe des virages : le milieu de la courbe doit passer par le point visé
    if compenser and n > 2:
        for _ in range(5):
            seg = np.diff(W, axis=0)
            d = np.maximum(np.linalg.norm(seg, axis=1), 1e-9)
            u = seg / d[:, None]
            c = tailles_virage(W, frac_virage)
            dec = np.zeros_like(W)
            dec[1:-1] = c[1:-1, None] * (u[1:] - u[:-1]) / 4.0
            W[1:-1][plan[1:-1]] = O[1:-1][plan[1:-1]] - dec[1:-1][plan[1:-1]]
    c = tailles_virage(W, frac_virage)
    rot = np.zeros(n, int)
    dcap = np.diff(cap)
    rot[:-1] = (dcap > 0).astype(int)        # Litchi : rotationdir = sens vers le waypoint suivant, 1 = horaire, 0 = anti-horaire (vérifié dans Litchi Hub le 23/11)
    vit = np.zeros(n)
    dd = np.linalg.norm(np.diff(W, axis=0), axis=1)
    for k in range(n - 1):
        if plan[k] and plan[k + 1]:
            vit[k] = dd[k] / max(tt[k + 1] - tt[k], 1e-3)
        elif k < i_deb:
            vit[k] = v0
        else:
            vit[k] = v1
    vit = np.clip(vit, drone.v_min, drone.v_max)
    m = Mission(W, cap, nac, vit, c, rot, i_deb, i_fin, tt)
    # vitesses : chaque segment doit durer comme dans la vidéo (une avance prise au départ n'est pas
    # « rattrapée » en ralentissant ailleurs : ce serait une déformation du rythme)
    for _ in range(iters_vitesse):
        sim = simuler(m, drone)
        dur = np.diff(sim['t_bord'])
        for k in range(i_deb, i_fin):
            T = tt[k + 1] - tt[k]
            if T > 1e-3 and dur[k] > 1e-3:
                vit[k] = np.clip(vit[k] * dur[k] / T, drone.v_min, drone.v_max)
        m.vitesse = vit.copy()
    return m


def mission_reguliere(cible, drone, espacement=4.0):
    """Méthode de drone_path.py : un waypoint tous les `espacement` m, virages de 0,45 × espacement."""
    L = cible.s[-1]
    n = int(min(99, max(2, round(L / espacement) + 1)))
    s = np.linspace(0, L, n)
    P = np.c_[[np.interp(s, cible.s, cible.P[:, i]) for i in range(3)]].T
    cap = np.interp(s, cible.s, cible.cap)
    nac = np.interp(s, cible.s, cible.nacelle)
    tt = np.interp(s, cible.s, cible.t)
    vit = np.clip(np.diff(s) / np.maximum(np.diff(tt), 1e-3), 0.5, drone.v_max)
    vit = np.r_[vit, vit[-1]]
    c = np.full(n, round(min(espacement * 0.45, 8.0), 1))
    c[0] = c[-1] = 0.2
    return Mission(P, cap, nac, vit, c, np.zeros(n, int), 0, n - 1, tt)


def _ecart_corde(cible, a, b, tol):
    """Écart de la cible à ce que Litchi ferait entre a et b (ligne droite, cap/nacelle/temps linéaires)."""
    j = np.arange(a + 1, b)
    if len(j) == 0:
        return j, np.zeros(0)
    s = cible.s
    lam = (s[j] - s[a]) / max(s[b] - s[a], 1e-9)
    A, B = cible.P[a], cible.P[b]
    AB = B - A
    tproj = np.clip(((cible.P[j] - A) @ AB) / max(AB @ AB, 1e-12), 0, 1)
    d_pos = np.linalg.norm(cible.P[j] - (A + tproj[:, None] * AB), axis=1)
    d_cap = np.abs(cible.cap[j] - (cible.cap[a] + lam * (cible.cap[b] - cible.cap[a])))
    d_nac = np.abs(cible.nacelle[j] - (cible.nacelle[a] + lam * (cible.nacelle[b] - cible.nacelle[a])))
    d_t = np.abs(cible.t[j] - (cible.t[a] + lam * (cible.t[b] - cible.t[a])))
    return j, np.maximum.reduce([d_pos / tol.position, np.maximum(d_cap, d_nac) / tol.visee, d_t / tol.rythme])


def analyser_zones(cible, det, sc, tol=Tolerances(), drone=Drone()):
    """Repère les passages hors tolérance, leur cause probable, et affine le verdict de `sc`."""
    N = len(cible)
    noms = ('position', 'visée', 'rythme')
    tols = (tol.position, tol.visee, tol.rythme)
    ecarts = np.vstack([det['e_pos'] / tol.position, det['e_vis'] / tol.visee, np.abs(det['e_t']) / tol.rythme])
    hors = ecarts.max(axis=0) > 1.0
    restes = []
    excuse = np.zeros(N, bool)
    if hors.any():
        tt = cible.t
        T = tt[-1]
        fen_sp = fenetres_sur_place(cible)
        nl = max(3, int(round((N - 1) / max(T - tt[0], 1e-6) * 0.8)) | 1)
        v_o = np.gradient(lisser(cible.s, nl), tt)
        a_o = np.abs(np.gradient(lisser(v_o, nl), tt))
        j = np.nonzero(hors)[0]
        coupe = np.nonzero(np.diff(j) > 1)[0]
        groupes = []
        for deb, fin in zip(np.r_[j[0], j[coupe + 1]], np.r_[j[coupe], j[-1]]):
            if groupes and tt[deb] - tt[groupes[-1][1]] < 0.5:
                groupes[-1][1] = fin
            else:
                groupes.append([deb, fin])
        for deb, fin in groupes:
            z = slice(max(deb - 2, 0), min(fin + 3, N))
            q = int(np.argmax(ecarts[:, deb:fin + 1].max(axis=1)))
            quoi = noms[q]
            sur_place = any(a0 < tt[fin] and b0 > tt[deb] for a0, b0 in fen_sp)
            depart = tt[deb] < 0.3 * T and np.abs(v_o[:deb + 1]).min() < 0.3
            arrivee = tt[fin] > 0.7 * T and np.abs(v_o[fin:]).min() < 0.3
            code = 'autre'
            if quoi == 'visée' and sur_place:
                code, cause = 'sur_place', "rotation presque sur place : une mission à waypoints ne peut pas la faire sans se déplacer"
            elif quoi == 'rythme' and a_o[z].max() > drone.a_long:
                code, cause = 'acceleration', (f"accélération plus forte que celle du drone ({a_o[z].max():.1f} m/s² pour "
                                               f"{drone.a_long} supposés)")
            elif quoi == 'rythme' and (depart or arrivee):
                code, cause = 'depart_arrivee', ("départ ou arrêt plus progressif que l'accélération du drone (Litchi garde "
                                                 "une vitesse constante entre deux waypoints, espacés d'au moins 0,6 m)")
            else:
                cause = "limite du nombre de waypoints ou du modèle de vol"
            if code == 'depart_arrivee':
                excuse[deb:fin + 1] = True
            restes.append(dict(de_s=round(float(tt[deb]), 2), a_s=round(float(tt[fin]), 2), ecart=quoi,
                               valeur_max=round(float(ecarts[q, deb:fin + 1].max() * tols[q]), 2), code=code, cause=cause))
    sc['zones_hors_tolerance'] = restes
    e_coeur = ecarts.copy()
    e_coeur[2, excuse] = 0.0          # seul le rythme est excusé au départ / à l'arrêt
    coeur = e_coeur.max()
    if sc['verdict'] != 'fidèle' and excuse.any() and coeur <= 1.0:
        sc['verdict'] = 'fidèle hors départ/arrêt'
    return sc


def planifier(cible, drone=Drone(), tol=Tolerances(), max_wp=99, elan=True, d_min=0.62, alt_min=2.0, log=None):
    """Ajoute des waypoints là où le vol simulé s'écarte de la cible, jusqu'aux tolérances."""
    N = len(cible)
    idx = [0, N - 1]
    meilleur, bloques, historique = None, set(), []
    for it in range(60):
        m = construire_mission(cible, idx, drone, elan=elan, alt_min=alt_min)
        sim = simuler(m, drone)
        sc, det = comparer(cible, sim, m.i_deb, m.i_fin, tol)
        historique.append((len(m), sc['ecart_normalise_max']))
        if log:
            log(f"  {len(m):3d} waypoints : position {sc['position_m']['max']:.2f} m, visée "
                f"{sc['visee_deg']['max']:.2f}°, rythme {sc['rythme_s']['max']:.2f} s -> {sc['verdict']}")
        # meilleure mission = le moins d'écart cumulé hors tolérance, puis le moins de waypoints
        en_abs = np.maximum.reduce([det['e_pos'] / tol.position, det['e_vis'] / tol.visee, np.abs(det['e_t']) / tol.rythme])
        cle = (round(float(np.mean(np.clip(en_abs - 1.0, 0.0, None))), 4), len(m))
        if meilleur is None or cle < meilleur[0]:
            meilleur = (cle, m, sim, sc, det)
        # écart normalisé par échantillon (rythme : écart propre au segment, hors dérive accumulée)
        en = np.maximum.reduce([det['e_pos'] / tol.position, det['e_vis'] / tol.visee, np.abs(det['e_t']) / tol.rythme])
        nouveaux = []
        for a, b in zip(idx[:-1], idx[1:]):
            demi_tour = abs(cible.cap[b] - cible.cap[a]) >= 150.0
            if (en[a:b + 1].max() <= 1.0 and not demi_tour) or (a, b) in bloques:
                continue
            j, dev = _ecart_corde(cible, a, b, tol)
            if len(j) == 0:
                bloques.add((a, b))
                continue
            score = np.maximum(dev, en[j])
            ok = (np.linalg.norm(cible.P[j] - cible.P[a], axis=1) >= d_min) & \
                 (np.linalg.norm(cible.P[j] - cible.P[b], axis=1) >= d_min)
            if not ok.any():
                bloques.add((a, b))
                continue
            score = np.where(ok, score, -1)
            nouveaux.append((float(en[a:b + 1].max()), int(j[int(np.argmax(score))])))
        budget = max_wp - len(m)
        if not nouveaux or budget <= 0:
            break
        nouveaux.sort(reverse=True)
        idx = sorted(set(idx) | {j for _, j in nouveaux[:budget]})
    _, m, sim, sc, det = meilleur
    sc['segments_bloques_s'] = [[round(float(cible.t[a]), 2), round(float(cible.t[b]), 2)] for a, b in sorted(bloques)]
    analyser_zones(cible, det, sc, tol, drone)
    sc['iterations'] = historique
    return m, sim, sc, det

# ---------------------------------------------------------------------------
# Entrées / sorties Litchi
# ---------------------------------------------------------------------------


def verifier_mission(m):
    al = []
    if len(m) > 99:
        al.append(dict(niveau='attention', code='trop_de_waypoints', message=f"{len(m)} waypoints : Litchi en accepte 99."))
    d = np.linalg.norm(np.diff(m.P, axis=0), axis=1)
    if (d < D_MIN_LITCHI).any():
        al.append(dict(niveau='attention', code='waypoints_trop_proches',
                       message=f"{int((d < D_MIN_LITCHI).sum())} paires de waypoints à moins de 0,6 m : refusées par Litchi."))
    return al


def ecrire_csv(m, chemin, lat0, lon0):
    lat, lon = enu_vers_latlon(m.P[:, 0], m.P[:, 1], lat0, lon0)
    actions = ",".join(["-1,0"] * 15)
    lignes = [LITCHI_HEADER]
    for i in range(len(m)):
        lignes.append(f"{lat[i]:.8f},{lon[i]:.8f},{m.P[i, 2]:.2f},{m.cap[i] % 360:.1f},{max(m.virage[i], 0.2):.2f},"
                      f"{int(m.rotation[i])},2,{m.nacelle[i]:.1f},{actions},0,{m.vitesse[i]:.2f},0,0,0,0,-1,-1")
    with open(chemin, 'w', newline='\n', encoding='utf-8') as f:
        f.write("\n".join(lignes) + "\n")


def ecrire_kml(m, chemin, lat0, lon0, nom="Mission"):
    lat, lon = enu_vers_latlon(m.P[:, 0], m.P[:, 1], lat0, lon0)
    coords = " ".join(f"{lo:.8f},{la:.8f},{z:.2f}" for la, lo, z in zip(lat, lon, m.P[:, 2]))
    with open(chemin, 'w', encoding='utf-8') as f:
        f.write("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<kml xmlns=\"http://www.opengis.net/kml/2.2\"><Document>"
                f"<name>{nom}</name><Placemark><name>{nom}</name><LineString><altitudeMode>relativeToGround</altitudeMode>"
                f"<coordinates>{coords}</coordinates></LineString></Placemark></Document></kml>\n")


def lire_csv_litchi(chemin, lat0, lon0, vitesse_croisiere=5.0):
    with open(chemin, newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    g = lambda k: np.array([float(r[k]) for r in rows])
    e, n = latlon_vers_enu(g('latitude'), g('longitude'), lat0, lon0)
    cap = np.degrees(np.unwrap(np.radians(g('heading(deg)'))))
    vit = g('speed(m/s)')
    vit = np.where(vit > 0, vit, vitesse_croisiere)
    return Mission(np.c_[e, n, g('altitude(m)')], cap, g('gimbalpitchangle'), vit, g('curvesize(m)'),
                   g('rotationdir').astype(int), 0, len(rows) - 1)

# ---------------------------------------------------------------------------
# Programme principal
# ---------------------------------------------------------------------------


def preparer(traj_brute, echelle=1.0, cap=0.0, temps='auto', drone=Drone(), alt_min=2.0):
    """Placement + diagnostic + cible atteignable. `temps` : facteur de ralentissement ou 'auto'."""
    placee = placer(traj_brute, echelle, cap, 1.0)
    alertes, facteur, mesures = diagnostiquer(placee, drone, alt_min)
    f = facteur if temps == 'auto' else float(temps)
    if f != 1.0:
        placee = placer(traj_brute, echelle, cap, f)
        if temps != 'auto' and f < facteur:
            alertes.append(dict(niveau='attention', code='temps_force',
                                message=f"--temps {f} est sous le minimum conseillé ({facteur:.2f}) : écarts de rythme attendus."))
    cible = cible_atteignable(placee, drone, alt_min)
    return placee, cible, alertes, f, mesures


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('trajectoire')
    ap.add_argument('--lat', type=float, required=True, help="latitude du point de décollage")
    ap.add_argument('--lon', type=float, required=True, help="longitude du point de décollage")
    ap.add_argument('--echelle', type=float, default=1.0, help="agrandissement du mouvement (défaut 1)")
    ap.add_argument('--cap', type=float, default=0.0, help="rotation du mouvement (°, 0 = tel quel)")
    ap.add_argument('--temps', default='auto', help="ralentissement du vol (1 = durée de la vidéo ; auto = minimum faisable)")
    ap.add_argument('--alt-min', type=float, default=2.0)
    ap.add_argument('--tol-position', type=float, default=0.30)
    ap.add_argument('--tol-visee', type=float, default=1.5)
    ap.add_argument('--tol-rythme', type=float, default=0.20)
    ap.add_argument('--max-wp', type=int, default=99)
    ap.add_argument('--sans-elan', action='store_true', help="pas de points d'élan avant / après le plan")
    ap.add_argument('--simuler', default=None, help="noter un CSV Litchi existant au lieu d'en créer un")
    ap.add_argument('--out', default='mission')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    drone = Drone()
    tol = Tolerances(a.tol_position, a.tol_visee, a.tol_rythme)
    brute = charger_trajectoire(a.trajectoire)
    placee, cible, alertes, f, mesures = preparer(brute, a.echelle, a.cap, a.temps, drone, a.alt_min)
    print(f"{len(brute)} images, {brute.t[-1] - brute.t[0]:.1f} s ; trajet {placee.s[-1]:.1f} m ; vol {f:.2f}× plus lent que la vidéo")
    if a.simuler:
        m = lire_csv_litchi(a.simuler, a.lat, a.lon)
        dist = lambda p: np.linalg.norm(m.P - p, axis=1)
        m.i_deb = int(np.argmin(dist(cible.P[0])))
        m.i_fin = m.i_deb + int(np.argmin(dist(cible.P[-1])[m.i_deb:]))
        sim = simuler(m, drone)
        sc, det = comparer(cible, sim, m.i_deb, m.i_fin, tol)
        analyser_zones(cible, det, sc, tol, drone)
    else:
        m, sim, sc, det = planifier(cible, drone, tol, a.max_wp, not a.sans_elan, alt_min=a.alt_min, log=print)
        ecrire_csv(m, os.path.join(a.out, 'mission_litchi.csv'), a.lat, a.lon)
        ecrire_kml(m, os.path.join(a.out, 'mission.kml'), a.lat, a.lon, brute.nom)
    alertes += verifier_mission(m)
    rapport = dict(source=a.trajectoire, waypoints=len(m), facteur_temps=round(f, 3), score=sc,
                   alertes=alertes, mesures_video=mesures, drone=asdict(drone), tolerances=asdict(tol),
                   reglages_litchi="Heading Mode = Custom, Path Mode = Curved Turns, Rotation Direction = Managed")
    json.dump(rapport, open(os.path.join(a.out, 'rapport.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    try:
        from apercu_mission import figure_mission
        figure_mission(os.path.join(a.out, 'apercu.png'), placee, cible, [(f"{len(m)} waypoints", m, sim, det)],
                       titre=f"{brute.nom} — {sc['verdict']}")
    except ImportError:
        pass
    print(f"verdict : {sc['verdict']} — position max {sc['position_m']['max']} m, visée max {sc['visee_deg']['max']}°, "
          f"rythme max {sc['rythme_s']['max']} s, {len(m)} waypoints")
    for al in alertes:
        print(f"  [{al['niveau']}] {al['message']}")
    for z in sc.get('zones_hors_tolerance', []):
        print(f"  [écart] {z['de_s']}–{z['a_s']} s de vol : {z['ecart']} jusqu'à {z['valeur_max']} — {z['cause']}")
    print(f"fichiers dans {a.out}/")


if __name__ == '__main__':
    main()
