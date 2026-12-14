#!/usr/bin/env python3
"""
journal_vol.py — journal de vol (KML Airdata ou DJI) → calage de la vidéo réelle sur la mission simulée.

KML Airdata (« Camera » ou « Video Only ») : lignes continues, un point toutes les 0,5 s ; morceaux #LineBlue = caméra qui
enregistre ; repères « Video Start » / « Photo Taken » avec leur temps de vol (à la seconde). Les repères donnent l'heure de
chaque point (interpolée par le numéro du point, 0,5 s/point au-delà). KML sans repère (FlightRecord DJI) : 10 points/s supposés.

Calage : pour chaque passage filmé, on cherche le décalage o et la vitesse v tels que, la seconde τ de la vidéo
correspondant au moment (τ − o) / v de la mission, les positions du journal tombent sur le tracé simulé (écart médian en mètres,
hauteur recalée par une constante libre : altitude du journal absolue, mission en hauteur au-dessus du départ).

  python journal_vol.py vol.kml                      (résumé : passages filmés)
"""
import json, math, os, re, sys
import numpy as np

R_TERRE = 6378137.0


def lire_kml(texte):
    chaines = [(m.group(1), [tuple(map(float, l.split(',')[:3])) for l in m.group(2).split() if l.count(',') >= 1])
               for m in re.finditer(r'<styleUrl>#?([\w-]*)</styleUrl>\s*<LineString>.*?<coordinates>(.*?)</coordinates>', texte, re.S)]
    if not any(p for _, p in chaines):   # KML sans style (FlightRecord DJI) : toutes les LineString
        chaines = [('', [tuple(map(float, l.split(',')[:3])) for l in m.group(1).split() if l.count(',') >= 1])
                   for m in re.finditer(r'<LineString>.*?<coordinates>(.*?)</coordinates>', texte, re.S)]
    # points, numéro de « suite continue » (une chaîne vide entre deux passages = trou dans le temps) et numéro de chaîne
    P, suite, chaine = [], [], []
    s_id = 0; filmees = []
    for c, (st, pts) in enumerate(chaines):
        if not pts:
            s_id += 1; continue
        if st == 'LineBlue':
            filmees.append(c)
        for k, p in enumerate(pts):
            p = p if len(p) == 3 else (p[0], p[1], 0.0)
            if P and k == 0 and tuple(P[-1]) == p and suite[-1] == s_id:
                chaine[-1] = c if st == 'LineBlue' else chaine[-1]
                continue
            P.append(p); suite.append(s_id); chaine.append(c)
    if len(P) < 2:
        raise ValueError("aucun tracé trouvé dans ce KML")
    P = np.array(P, float); suite = np.array(suite); chaine = np.array(chaine)
    airdata = 'airdata' in texte.lower()
    reperes = []
    for m in re.finditer(r'<name>(Video Start|Photo Taken)</name>.*?Flight time:\s*<B>(\d+)m\s*(\d+)s</B>.*?<coordinates>([^<]+)</coordinates>',
                         texte, re.S):
        c = tuple(map(float, m.group(4).split(',')[:2]))
        d = np.abs(P[:, 0] - c[0]) + np.abs(P[:, 1] - c[1]); i = int(np.argmin(d))
        if d[i] < 2e-6:   # +0,5 s : le temps de vol affiché est tronqué à la seconde
            reperes.append((i, int(m.group(2)) * 60 + int(m.group(3)) + 0.5, m.group(1) == 'Video Start'))
    dt0 = 0.5 if airdata else 0.1
    t = np.full(len(P), np.nan); dts = []
    for s_ in np.unique(suite):
        ii = np.where(suite == s_)[0]
        rr = [r for r in reperes if suite[r[0]] == s_]
        if len(rr) >= 3 and np.ptp([r[0] for r in rr]) > 20:
            a, b = np.polyfit([r[0] for r in rr], [r[1] for r in rr], 1)
            if 0.05 < a < 2:
                t[ii] = b + a * ii; dts.append(a); continue
        if rr:
            r0 = min(rr, key=lambda r: r[0])
            t[ii] = r0[1] + (ii - r0[0]) * dt0
    temps_sur = bool(np.isfinite(t).all()) and bool(reperes)
    if not np.isfinite(t).all():
        t = np.where(np.isfinite(t), t, np.arange(len(P)) * dt0)
    dt = float(np.median(dts)) if dts else dt0
    videos = []
    for c in filmees:
        ii = np.where(chaine == c)[0]
        if len(ii) < 2:
            continue
        vs = [r for r in reperes if r[2] and abs(r[0] - ii[0]) <= 2]
        t0 = vs[0][1] if vs else float(t[ii[0]])
        videos.append(dict(i0=int(ii[0]), i1=int(ii[-1]), debut=round(t0, 2), duree=round(float(t[ii[-1]] - t[ii[0]]), 1)))
    return dict(lon=P[:, 0], lat=P[:, 1], alt=P[:, 2], t=t, dt=dt, videos=videos, temps_sur=temps_sur, airdata=airdata)


def resume(J):
    mm = lambda s: f"{int(s // 60):02d}:{int(s % 60):02d}"
    return dict(points=len(J['t']), cadence=round(1 / J['dt'], 2), temps_sur=J['temps_sur'],
                videos=[dict(debut=mm(v['debut']), duree=v['duree']) for v in J['videos']])


def vers_enu(J, lat0, lon0):
    e = np.radians(J['lon'] - lon0) * R_TERRE * math.cos(math.radians(lat0))
    n = np.radians(J['lat'] - lat0) * R_TERRE
    return np.c_[e, n, J['alt']]


def caler(J, sim, lat0, lon0, duree_video=None, log=print):
    r = caler_tous(J, sim, lat0, lon0, duree_video, log)
    return min(r, key=lambda x: x['cout']) if r else None


def caler_tous(J, sim, lat0, lon0, duree_video=None, log=print):
    """sim = {'P': [[e, n, u]…] (mètres autour du départ, u au-dessus du sol du départ), 'dt': s}.
    Renvoie le meilleur passage : {decalage, vitesse, ecart_m, couverture, video} ; None si rien ne colle."""
    S = np.asarray(sim['P'], float); dts = float(sim['dt']); Ts = (len(S) - 1) * dts
    ts = np.arange(len(S)) * dts
    X = vers_enu(J, lat0, lon0)
    passages = J['videos'] or [dict(i0=0, i1=len(X) - 1, debut=float(J['t'][0]), duree=float(J['t'][-1] - J['t'][0]))]
    tous = []
    # tri rapide : un passage qui ne passe jamais à moins de 40 m du tracé n'est pas essayé
    Sd = S[::max(1, len(S) // 200)]
    for num, pv in enumerate(passages):
        i0, i1 = pv['i0'], pv['i1']
        if i1 - i0 < 6:
            continue
        tau = J['t'][i0:i1 + 1] - pv['debut']            # seconde dans la vidéo
        Q = X[i0:i1 + 1]
        dmin = np.sqrt(((Q[:, None, :2] - Sd[None, :, :2]) ** 2).sum(2)).min()
        if dmin > 40:
            continue

        def cout(o, v):
            tm = (tau - o) / v
            ok = (tm >= 0) & (tm <= Ts)
            if ok.sum() < 6:
                return 1e9, 0.0
            Sm = np.stack([np.interp(tm[ok], ts, S[:, k]) for k in range(3)], 1)
            dz = np.median(Q[ok, 2] - Sm[:, 2])
            d = np.sqrt(((Q[ok, :2] - Sm[:, :2]) ** 2).sum(1) + (Q[ok, 2] - dz - Sm[:, 2]) ** 2)
            cov = (tm[ok].max() - tm[ok].min()) / max(Ts, 1e-6)
            return float(np.median(d)) + 8.0 * max(0.0, 0.8 - cov), cov
        dur = float(tau[-1])
        b = (1e9, 0, 1, 0)
        # le vol réel suit la mission à vitesse réelle (×1) : seul le décalage est cherché
        for v in [1.0]:
            for o in np.arange(-0.9 * Ts * v, dur, 0.5):
                c, cov = cout(o, v)
                if c < b[0]:
                    b = (c, o, v, cov)
        c0, o0, v0, _ = b
        for v in [1.0]:
            for o in np.arange(o0 - 0.6, o0 + 0.61, 0.05):
                c, cov = cout(o, v)
                if c < b[0]:
                    b = (c, o, v, cov)
        c, o, v, cov = b
        pen = 0.0
        if duree_video and J['videos']:
            pen = 0.3 * max(0.0, abs(pv['duree'] - duree_video) - 2.0)     # durée du passage ≠ durée de la vidéo envoyée
        r = dict(decalage=round(float(o), 2), vitesse=round(float(v), 3), ecart_m=round(c, 2), couverture=round(float(cov), 2),
                 video=dict(debut=pv['debut'], duree=pv['duree']), passage=num, cout=c + pen)
        log(f"journal : passage filmé à {int(pv['debut'] // 60):02d}:{int(pv['debut'] % 60):02d} ({pv['duree']:.0f} s) → "
            f"écart médian {c:.1f} m, début {o:.2f} s, ×{v:.2f}")
        tous.append(r)
    return tous


MOIS = dict(jan=1, feb=2, mar=3, apr=4, may=5, jun=6, jul=7, aug=8, sep=9, oct=10, nov=11, dec=12)


def heure_depart(nom):
    """« Dec-12th-2026-10-17AM-… » (Airdata) ou « …2026-12-12_10-17-… » → datetime local, sinon None."""
    import datetime as D
    m = re.search(r'([A-Za-z]{3})-(\d{1,2})(?:st|nd|rd|th)?-(\d{4})-(\d{1,2})-(\d{2})(AM|PM)', nom)
    if m and m.group(1).lower() in MOIS:
        h = int(m.group(4)) % 12 + (12 if m.group(6) == 'PM' else 0)
        return D.datetime(int(m.group(3)), MOIS[m.group(1).lower()], int(m.group(2)), h, int(m.group(5)))
    m = re.search(r'(20\d{2})[-_]?(\d{2})[-_]?(\d{2})[ _T-]?(\d{2})[-_:h]?(\d{2})', nom)
    if m:
        try:
            return D.datetime(*map(int, m.groups()))
        except ValueError:
            return None
    return None


def heure_video(nom):
    """DJI_20261212102412_0005_D.MP4 / dji_fly_20261212_102412_… → datetime local de début d'enregistrement, sinon None."""
    import datetime as D
    m = re.search(r'(20\d{2})(\d{2})(\d{2})_?(\d{2})(\d{2})(\d{2})', os.path.basename(nom))
    if m:
        try:
            return D.datetime(*map(int, m.groups()))
        except ValueError:
            return None
    return None


def associer_videos(J, nom_vol, videos):
    """videos = [(chemin, durée s)] → {numéro de passage: chemin}. Heure du nom de fichier (± 2 min autour de l'heure du
    vol + temps de vol du passage) puis durée (± 3 s) ; sans heure : durée seule, si elle ne désigne qu'un passage."""
    dep = heure_depart(nom_vol); res = {}; pris = set()
    cands = []
    for ch, du in videos:
        hv = heure_video(ch)
        for k, pv in enumerate(J['videos']):
            dd = abs((du or 0) - pv['duree']) if du else 99
            if dep and hv:
                dt = abs((hv - dep).total_seconds() - pv['debut'])
                if dt <= 120 and dd <= 4:
                    cands.append((dt / 30 + dd, k, ch))
            elif dd <= 3:
                autres = [q for q in J['videos'] if abs(q['duree'] - du) <= 3]
                if len(autres) == 1:
                    cands.append((10 + dd, k, ch))
    for c, k, ch in sorted(cands):
        if k not in res and ch not in pris:
            res[k] = ch; pris.add(ch)
    return res


if __name__ == '__main__':
    J = lire_kml(open(sys.argv[1], encoding='utf-8', errors='replace').read())
    print(json.dumps(resume(J), ensure_ascii=False, indent=1))
