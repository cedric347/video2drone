#!/usr/bin/env python3
"""
montage_4.py — vidéo de comparaison en 4 vues synchronisées, pour ordinateur et téléphone.

  1 Plan d'origine (extrait.mp4 de l'analyse)      2 Reconstitution 3D (vue extérieure, calculée ici)
  3 Vue drone dans le logiciel (POV, calculée ici)  4 Vol réel (la vidéo tournée par le drone)

Sorties dans analyses/<slug>/montage/ :
  <nom de l'extrait>_ordinateur.mp4  1920×1080, grille 2×2
  <nom de l'extrait>_telephone.mp4   1080×1920, 4 bandes empilées

  python montage_4.py analyses/<slug> --reel DJI_0042.MP4
  python montage_4.py --choisir --reel DJI_0042.MP4                 (liste les analyses, on tape le numéro)
  python montage_4.py analyses/<slug> --reel vol.mp4 --decalage-reel 12.4 --vitesse-reel 1.15
  python montage_4.py analyses/<slug> --reel vol.mp4 --recon capture_3d.mp4 --pov capture_pov.mp4
  python montage_4.py analyses/<slug> --reel vol.mp4 --images analyses/<slug>/montage/_images   (lancé par la page Carte)

Avec --images (bouton « Vidéo 4 vues » de la page Carte) : vue drone et vue 3D filmées sur la carte 3D (Google 3D, LiDAR,
maquettes) au rythme du vol simulé de la mission ; le film suit ce vol (assombri pendant l'élan et la sortie) et la synchro
du vol réel se fait sur la vue drone filmée.
Synchro du vol réel : automatique. Le mouvement de l'image (panoramique, bascule, zoom avant/arrière) est mesuré
dans le plan d'origine et dans le vol réel, puis on cherche le début et la vitesse du vol réel qui collent le mieux
(une mission Litchi est souvent plus lente que le film). --decalage-reel / --vitesse-reel imposent les valeurs.
Ne dépend que de numpy, opencv, Pillow et ffmpeg (celui d'imageio-ffmpeg si ffmpeg n'est pas installé).
"""
import argparse, json, math, os, re, shutil, subprocess, sys, time, unicodedata
import numpy as np, cv2

ICI = os.path.dirname(os.path.abspath(__file__))
PW, PH = 1280, 720                       # taille de travail d'une vue (16:9)
FOND = (19, 18, 17)                      # BGR, gris neutre sombre
ACCENT = (255, 179, 79)                  # BGR (#4fb3ff) : trajet parcouru
SUJET = (216, 79, 255)                   # BGR (#ff4fd8)


def ffmpeg_exe():
    exe = shutil.which('ffmpeg')
    if exe is None:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    return exe


def duree_video(path):
    r = subprocess.run([ffmpeg_exe(), '-hide_banner', '-i', path], capture_output=True, text=True, errors='replace')
    m = re.search(r'Duration:\s*(\d+):(\d+):([\d.]+)', r.stderr)
    if not m:
        raise SystemExit(f"Vidéo illisible : {path}")
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))


def nom_fichier(t):
    t = t.replace(':', '.').replace('—', '-').replace('–', '-')
    t = re.sub(r'[^\w .\-]+', ' ', t, flags=re.UNICODE)
    return re.sub(r'\s+', ' ', t).strip()[:80] or 'montage'


def mmss(t):
    t = max(0.0, t); return f"{int(t // 60)}:{t % 60:04.1f}"


# ---------------------------------------------------------------- lecture vidéo par ffmpeg (tout codec, rotation gérée)
class Lecteur:
    """Images prêtes à l'emploi (PW×PH, bandes neutres) au rythme de sortie ; temps source = debut + vitesse × t.
    Avant le début de la source : image vide ; après la fin : dernière image."""

    def __init__(self, path, debut, vitesse, fps, duree, entree=None):
        self.vide = np.full((PH, PW, 3), FOND, np.uint8); self.der = self.vide
        self.attente = 0
        if debut < 0:                                   # la source commence après le début du plan
            self.attente = int(round(-debut / vitesse * fps)); debut = 0.0
        vf = (f"setpts=(PTS-STARTPTS)/{vitesse:.6f},fps={fps},"
              f"scale={PW}:{PH}:force_original_aspect_ratio=decrease,"
              f"pad={PW}:{PH}:(ow-iw)/2:(oh-ih)/2:color=0x{FOND[2]:02x}{FOND[1]:02x}{FOND[0]:02x},format=bgr24")
        entree = entree or ['-hwaccel', 'auto', '-ss', f'{debut:.3f}', '-i', path]
        cmd = [ffmpeg_exe(), '-v', 'error', *entree, '-t', f'{duree * vitesse + 1:.3f}', '-an', '-vf', vf, '-f', 'rawvideo', '-']
        self.p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=PW * PH * 3 * 2)

    def suivante(self):
        if self.attente > 0:
            self.attente -= 1; return self.vide
        b = self.p.stdout.read(PW * PH * 3)
        if len(b) == PW * PH * 3:
            self.der = np.frombuffer(b, np.uint8).reshape(PH, PW, 3)
        return self.der

    def fermer(self):
        try:
            self.p.stdout.close(); self.p.kill()
        except Exception:
            pass


class LecteurTemps:
    """Film lu à des moments imposés (non décroissants) : horloge du vol simulé → moment du film. None = hors du plan
    (élan, sortie) : image du bord du plan, assombrie."""

    def __init__(self, path, debut, duree, fps_lecture=60):
        self.fps = fps_lecture; self.debut = debut; self.duree = duree
        vf = (f"fps={fps_lecture},scale={PW}:{PH}:force_original_aspect_ratio=decrease,"
              f"pad={PW}:{PH}:(ow-iw)/2:(oh-ih)/2:color=0x{FOND[2]:02x}{FOND[1]:02x}{FOND[0]:02x},format=bgr24")
        self.p = subprocess.Popen([ffmpeg_exe(), '-v', 'error', '-ss', f'{debut:.3f}', '-i', path, '-t', f'{duree + 0.5:.3f}',
                                   '-an', '-vf', vf, '-f', 'rawvideo', '-'], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.i = -1; self.im = np.full((PH, PW, 3), FOND, np.uint8)

    def au(self, tp):
        hors = tp is None or tp < -0.02 or tp > self.duree + 0.02
        if tp is None:
            tp = self.duree if self.i > 0 else 0.0
        k = int(round(min(max(tp, 0.0), self.duree) * self.fps))
        while self.i < k:
            b = self.p.stdout.read(PW * PH * 3)
            if len(b) < PW * PH * 3:
                break
            self.im = np.frombuffer(b, np.uint8).reshape(PH, PW, 3); self.i += 1
        return cv2.convertScaleAbs(self.im, alpha=0.4) if hors else self.im

    def fermer(self):
        try:
            self.p.stdout.close(); self.p.kill()
        except Exception:
            pass


class Fixe:
    """Panneau fixe (vidéo absente) : fond neutre et une ligne de texte au centre."""

    def __init__(self, texte):
        self.im = np.full((PH, PW, 3), FOND, np.uint8)
        et = etiquette([texte], 34); h, w = et[0].shape[:2]
        coller(self.im, et, (PW - w) // 2, (PH - h) // 2)

    def suivante(self):
        return self.im

    def au(self, tp):
        return self.im

    def fermer(self):
        pass


# ---------------------------------------------------------------- mouvement de l'image (pour la synchro)
def entree_fichier(path, debut=0.0, duree=None):
    return ['-ss', f'{max(0, debut):.3f}', '-i', path] + (['-t', f'{duree:.3f}'] if duree else [])


def mouvement(entree, fps=10, w=320):
    """Par pas de 1/fps : déplacement du centre (x, y, en largeurs d'image), zoom (log échelle), rotation (rad)."""
    cmd = [ffmpeg_exe(), '-v', 'error', *entree]
    h = w * 9 // 16                       # image ramenée en 16:9 (le ratio ne compte pas pour la ressemblance)
    cmd += ['-an', '-vf', f'fps={fps},scale={w}:{h},format=gray', '-f', 'rawvideo', '-']
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    prev = None; out = []

    def images():
        while True:
            b = p.stdout.read(w * h)
            if len(b) < w * h:
                return
            yield np.frombuffer(b, np.uint8).reshape(h, w)
    frames = images()
    c = np.array([w / 2, h / 2, 1.0])
    for im in frames:
        if prev is not None:
            v = (0.0, 0.0, 0.0, 0.0)
            p0 = cv2.goodFeaturesToTrack(prev, 300, 0.01, 6)
            if p0 is not None and len(p0) >= 8:
                p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, im, p0, None, winSize=(21, 21), maxLevel=3)
                ok = st.ravel() == 1
                if ok.sum() >= 8:
                    M, _ = cv2.estimateAffinePartial2D(p0[ok], p1[ok], method=cv2.RANSAC, ransacReprojThreshold=1.5)
                    if M is not None:
                        d = M @ c - c[:2]; s = math.hypot(M[0, 0], M[1, 0])
                        v = (d[0] / w, d[1] / w, math.log(max(s, 1e-3)), math.atan2(M[1, 0], M[0, 0]))
            out.append(v)
        prev = im
    p.wait()
    return np.array(out, float).reshape(-1, 4)


def film_sur_horloge(F, film, fps_film):
    """Mouvement du film (pas de 0,1 s, temps du film) recalé sur l'horloge du vol simulé (pas de 0,1 s) :
    film[i] = moment du film à l'image i (fps_film) ; None (élan, sortie) = film arrêté au bord, donc aucun mouvement."""
    C = np.vstack([np.zeros(4), np.cumsum(F, 0)]); tf = np.arange(len(C)) / 10.0
    tp = np.array([np.nan if x is None else x for x in film], float)
    ok = np.where(np.isfinite(tp))[0]
    if len(ok) < 2:
        return F
    tp[:ok[0]] = tp[ok[0]]; tp[ok[-1] + 1:] = tp[ok[-1]]
    tp = np.interp(np.arange(len(tp)), ok, tp[ok]) if np.isnan(tp).any() else tp
    tm = np.arange(0, len(tp) / fps_film, 0.1)
    tpm = np.interp(tm * fps_film, np.arange(len(tp)), tp)
    return np.diff(np.stack([np.interp(tpm, tf, C[:, j]) for j in range(4)], 1), axis=0)


def synchro_auto(refs, reel, fenetre=None, decalage=None, vitesses=(0.6, 1.65), log=print, autour=None):
    """Cherche décalage (s dans la vidéo réelle) et vitesse (secondes réelles par seconde de la référence).
    refs = [(nom, mouvement à 10 i/s)] : on garde la référence dont le meilleur accord se détache le plus."""
    fps = 10.0
    a, b = fenetre if fenetre else (0.0, None)
    log("synchro : mouvement du vol réel (environ 1 s de calcul pour 10 s de vidéo)…")
    R0 = mouvement(entree_fichier(reel, a, (b - a) if b else None), fps)
    res = []
    for nom, F in refs:
        r = _synchro(F, R0, a, decalage, vitesses, fps, autour)
        if r:
            r['reference'] = nom; res.append(r)
            log(f"synchro sur {nom} : début {r['decalage']:.2f} s, ×{r['vitesse']:.2f}, ressemblance {r['score']:.2f} (autre {r['second']:.2f})")
    return max(res, key=lambda r: (r['score'] - max(r['second'], 0)) + 0.5 * r['score']) if res else None


AVANCE = 10.0   # la vidéo réelle peut commencer jusqu'à 10 s après le début (enregistrement lancé en retard)


def _synchro(F, R, a, decalage, vitesses, fps, autour=None):
    if len(F) < 20 or len(R) < 20:
        return None
    k = np.ones(3) / 3
    F = np.stack([np.convolve(F[:, j], k, 'same') for j in range(4)], 1)
    R = np.stack([np.convolve(R[:, j], k, 'same') for j in range(4)], 1)
    C = np.vstack([np.zeros(4), np.cumsum(R, 0)])            # position cumulée, C[j] au temps j/fps
    tr = np.arange(len(C)) / fps; Tr = tr[-1]
    Tf = len(F) / fps; T = np.arange(len(F) + 1) / fps
    var = (F ** 2).sum(0); w = var / var.sum()
    nF = np.sqrt(var) + 1e-12

    def scores(v, O):
        s = np.zeros(len(O))
        for j in range(4):
            if w[j] < 0.02:
                continue
            for i0 in range(0, len(O), 400):
                o = O[i0:i0 + 400]
                P = np.diff(np.interp(o[:, None] + v * T[None, :], tr, C[:, j]), axis=1)
                s[i0:i0 + 400] += w[j] * (P @ F[:, j]) / (np.sqrt((P ** 2).sum(1)) * nF[j] + 1e-12)
        return s

    if autour:                      # calage du journal de vol connu → affinage dans ±1,5 s et ±4 %
        o_, v_ = autour; o_ -= a; best = (-9, o_, v_)
        for v in np.arange(v_ - 0.04, v_ + 0.0401, 0.005):
            O = np.arange(o_ - 1.5, o_ + 1.501, 0.05)
            s = scores(v, O); i = int(np.argmax(s))
            if s[i] > best[0]:
                best = (s[i], O[i], v)
        return dict(decalage=float(best[1] + a), vitesse=float(best[2]), score=float(best[0]), second=-1.0)
    best = (-9, 0, 1)
    for v in np.arange(vitesses[0], vitesses[1] + 0.01, 0.03):
        if v * Tf >= Tr:
            continue
        O = np.arange(-AVANCE, Tr - v * Tf, 0.2) if decalage is None else np.array([decalage - a])
        if not len(O):
            continue
        s = scores(v, O); i = int(np.argmax(s))
        if s[i] > best[0]:
            best = (s[i], O[i], v)
    if best[0] < -1:
        return None
    sc, o0, v0 = best
    for v in np.arange(v0 - 0.03, v0 + 0.0301, 0.005):
        O = np.arange(max(-AVANCE, o0 - 0.4), min(Tr - v * Tf, o0 + 0.4), 0.02) if decalage is None else np.array([o0])
        if not len(O):
            continue
        s = scores(v, O); i = int(np.argmax(s))
        if s[i] > sc:
            sc, o0, v0 = s[i], O[i], v
    O = np.arange(-AVANCE, max(0.01, Tr - v0 * Tf), 0.2)
    s = scores(v0, O); loin = np.abs(O - o0) > 3
    second = float(s[loin].max()) if loin.any() else -1
    return dict(decalage=float(o0 + a), vitesse=float(v0), score=float(sc), second=second)


# ---------------------------------------------------------------- données de l'analyse
def charger_analyse(dossier):
    d = os.path.join(dossier, 'viewer', 'data')
    lj = lambda n, defaut: json.load(open(os.path.join(d, n), encoding='utf-8')) if os.path.exists(os.path.join(d, n)) else defaut
    traj = lj('trajectory.json', None)
    if not traj:
        raise SystemExit(f"Pas de trajectoire dans {d}")
    meta = lj('meta.json', {}); scene = lj('scene.json', {}); pts = lj('points.json', [])
    g = lambda k: np.array([float(r.get(k, 0) or 0) for r in traj])
    t = g('t'); t -= t[0]
    A = dict(t=t, P=np.c_[g('e'), g('n'), g('u')], cap=np.unwrap(np.radians(g('heading'))),
             nac=np.radians(g('pitch')), rol=np.radians(g('roll')), meta=meta, scene=scene)
    if pts:
        a = np.array(pts, float)
        A['X'] = a[:, :3]; A['col'] = a[:, [5, 4, 3]].astype(np.uint8) if a.shape[1] >= 6 else np.full((len(a), 3), 200, np.uint8)
    else:
        A['X'] = np.zeros((0, 3)); A['col'] = np.zeros((0, 3), np.uint8)
    A['video'] = os.path.join(d, meta['video_file']) if meta.get('video_file') else None
    A['video_offset'] = float(meta.get('video_offset', 0) or 0)
    A['hfov'] = float(meta.get('hfov', 60) or 60); A['aspect'] = float(meta.get('aspect', 16 / 9) or 16 / 9)
    A['nom'] = meta.get('name') or os.path.basename(os.path.normpath(dossier))
    # mobiles : temps de chaque image de la trajectoire
    A['mobiles'] = []
    for m in scene.get('mobiles', []) or []:
        tk = m.get('track') or []
        if len(tk) < 2:
            continue
        fr = np.array([min(int(q.get('frame', 0)), len(t) - 1) for q in tk])
        A['mobiles'].append(dict(t=t[fr], e=np.array([q['e'] for q in tk], float), n=np.array([q['n'] for q in tk], float),
                                 h=float(m.get('height', 1.7) or 1.7), sujet=bool(m.get('subject')),
                                 couleur=SUJET if m.get('subject') else (200, 160, 90)))
    A['volumes'] = [b for b in (scene.get('volumes') or []) if isinstance(b, dict)]
    return A


def pose(A, t):
    """Position et angles interpolés au temps t (s depuis le début du plan)."""
    tt = A['t']; t = min(max(t, tt[0]), tt[-1])
    P = np.array([np.interp(t, tt, A['P'][:, j]) for j in range(3)])
    return P, np.interp(t, tt, A['cap']), np.interp(t, tt, A['nac']), np.interp(t, tt, A['rol'])


def repere(cap, nac, rol):
    """Axes droite / haut / avant en ENU. Cap depuis le nord vers l'est, nacelle négative = vers le bas."""
    f = np.array([math.sin(cap) * math.cos(nac), math.cos(cap) * math.cos(nac), math.sin(nac)])
    d = np.array([math.cos(cap), -math.sin(cap), 0.0])
    h = np.cross(d, f)
    c, s = math.cos(rol), math.sin(rol)
    return d * c - h * s, d * s + h * c, f


def coin_volume(b):
    """Boîte de scene.json → 8 coins ENU (clés tolérantes), ou None."""
    e = b.get('e', b.get('x')); n = b.get('n', b.get('y'))
    if e is None or n is None:
        c = b.get('center') or b.get('centre')
        if not c:
            return None
        e, n = c[0], c[1]
    L = float(b.get('along', b.get('length', b.get('l', 0))) or 0); W = float(b.get('across', b.get('width', b.get('w', 0))) or 0)
    H = float(b.get('height', b.get('h', 0)) or 0); z0 = float(b.get('base', b.get('z', 0)) or 0)
    if L <= 0 or W <= 0 or H <= 0:
        return None
    a = math.radians(float(b.get('heading', b.get('angle', 0)) or 0))
    ax = np.array([math.sin(a), math.cos(a), 0]); ay = np.array([math.cos(a), -math.sin(a), 0])
    c0 = np.array([e, n, z0], float)
    return np.array([c0 + sx * L / 2 * ax + sy * W / 2 * ay + np.array([0, 0, z]) for z in (0, H) for sx, sy in
                     ((-1, -1), (1, -1), (1, 1), (-1, 1))])


ARETES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


# ---------------------------------------------------------------- rendu 3D logiciel (numpy + OpenCV)
class Camera:
    def __init__(self, C, axes, f, cx, cy):
        self.C = np.asarray(C, float); self.R = np.stack(axes); self.f = f; self.cx = cx; self.cy = cy

    def proj(self, X):
        Y = (np.asarray(X, float) - self.C) @ self.R.T          # droite, haut, avant
        z = Y[:, 2]; zs = np.where(z > 1e-6, z, 1e-6)
        return np.c_[self.cx + self.f * Y[:, 0] / zs, self.cy - self.f * Y[:, 1] / zs], z


def ligne3d(img, cam, P, coul, ep=1, pas=0.0, proche=0.15):
    """Polyligne 3D coupée au plan proche ; pas > 0 : segments découpés (pour les longues lignes au sol)."""
    P = np.asarray(P, float)
    if pas > 0 and len(P) >= 2:
        Q = [P[0]]
        for a, b in zip(P[:-1], P[1:]):
            k = max(1, int(np.linalg.norm(b - a) / pas))
            Q += [a + (b - a) * (i / k) for i in range(1, k + 1)]
        P = np.array(Q)
    uv, z = cam.proj(P); ok = z > proche
    lim = 4 * max(img.shape)
    seg = []
    for i in range(len(P)):
        if ok[i] and np.all(np.abs(uv[i]) < lim):
            seg.append(uv[i])
        else:
            if len(seg) >= 2:
                cv2.polylines(img, [np.round(np.array(seg) * 16).astype(np.int32)], False, coul, ep, cv2.LINE_AA, 4)
            seg = []
    if len(seg) >= 2:
        cv2.polylines(img, [np.round(np.array(seg) * 16).astype(np.int32)], False, coul, ep, cv2.LINE_AA, 4)


def points3d(img, cam, X, col, taille_ref, zref, tmax=5):
    if not len(X):
        return
    uv, z = cam.proj(X); H, W = img.shape[:2]
    ok = (z > 0.2) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    if not ok.any():
        return
    uv, z, col = uv[ok].astype(int), z[ok], col[ok]
    t = np.clip(np.round(taille_ref * zref / z), 1, tmax).astype(int)
    o = np.argsort(-z); uv, t, col, z = uv[o], t[o], col[o], z[o]
    for s in range(1, tmax + 1):                     # loin (petits) d'abord
        m = t == s
        if not m.any():
            continue
        x, y, c = uv[m, 0], uv[m, 1], col[m]
        for dy in range(-(s // 2), s - s // 2):
            for dx in range(-(s // 2), s - s // 2):
                xx = np.clip(x + dx, 0, W - 1); yy = np.clip(y + dy, 0, H - 1)
                img[yy, xx] = c


def pas_rond(x):
    e = 10 ** math.floor(math.log10(max(x, 1e-6)))
    for m in (1, 2, 5, 10):
        if m * e >= x:
            return m * e
    return 10 * e


class Rendu:
    """Les deux vues calculées : reconstitution (caméra extérieure fixe ou en lent tour) et POV (caméra du plan)."""

    def __init__(self, A, orbite_deg=20.0):
        self.A = A
        P = A['P']; X = A['X']
        allp = np.vstack([P] + ([X] if len(X) else []))
        lo = np.percentile(allp, 4, 0); hi = np.percentile(allp, 96, 0)
        lo = np.minimum(lo, P.min(0)); hi = np.maximum(hi, P.max(0))
        lo[2] = min(lo[2], 0.0)
        self.centre = (lo + hi) / 2; self.rayon = max(2.0, float(np.linalg.norm(hi - lo)) / 2)
        xy = P[:, :2] - P[:, :2].mean(0)
        if np.ptp(xy, 0).max() > 0.2:
            _, _, vt = np.linalg.svd(xy, full_matrices=False); ax = vt[0]
        else:
            ax = np.array([math.sin(A['cap'][0]), math.cos(A['cap'][0])])
        self.azi0 = math.atan2(-ax[1], ax[0])        # regarder le trajet de côté
        self.orbite = math.radians(orbite_deg)
        g = pas_rond(self.rayon / 6); E = self.rayon * 1.6
        c = np.round(self.centre[:2] / g) * g; k = np.arange(-E, E + g / 2, g)
        self.grille = [np.array([[c[0] + a, c[1] - E, 0], [c[0] + a, c[1] + E, 0]]) for a in k] + \
                      [np.array([[c[0] - E, c[1] + a, 0], [c[0] + E, c[1] + a, 0]]) for a in k]
        self.grille_pas = g
        self.vols = [v for v in (coin_volume(b) for b in A['volumes']) if v is not None]
        zc = np.linalg.norm(X - P.mean(0), axis=1) if len(X) else np.array([self.rayon])
        self.zmed = float(np.median(zc)) if len(zc) else self.rayon
        # fond : léger dégradé vertical, calculé une fois
        y = np.linspace(0, 1, PH)[:, None, None]
        self.fond = np.clip(np.array(FOND, float) + 14 * (1 - y), 0, 255).astype(np.uint8).repeat(PW, 1)
        # cadre POV : même place que le film (format du plan, contenu dans 16:9)
        a = A['aspect']
        self.pov_w, self.pov_h = (PW, int(round(PW / a))) if a >= PW / PH else (int(round(PH * a)), PH)

    def _mobiles(self, img, cam, t, traine=False, ep=2):
        for m in self.A['mobiles']:
            if not (m['t'][0] - 0.05 <= t <= m['t'][-1] + 0.05):
                continue
            e = np.interp(t, m['t'], m['e']); n = np.interp(t, m['t'], m['n'])
            if traine:
                k = m['t'] <= t
                if k.sum() >= 2:
                    ligne3d(img, cam, np.c_[m['e'][k], m['n'][k], np.zeros(k.sum())], tuple(int(c * 0.6) for c in m['couleur']), 1)
            ligne3d(img, cam, [[e, n, 0], [e, n, m['h']]], m['couleur'], ep + 2)
            uv, z = cam.proj([[e, n, m['h'] + 0.15]])
            if z[0] > 0.2:
                cv2.circle(img, tuple(np.round(uv[0] * 16).astype(int)), int(16 * max(3, ep + 1)), m['couleur'], -1, cv2.LINE_AA, 4)

    def recon(self, t, duree):
        A = self.A; img = self.fond.copy()
        azi = self.azi0 + self.orbite * (t / max(duree, 1e-6) - 0.5); el = math.radians(28)
        fov = math.radians(50); dist = self.rayon / math.tan(fov / 2) * 1.05
        vers = np.array([math.cos(el) * math.cos(azi), math.cos(el) * math.sin(azi), math.sin(el)])
        C = self.centre + vers * dist
        f = -vers; d = np.cross(f, [0, 0, 1]); d /= np.linalg.norm(d); h = np.cross(d, f)
        cam = Camera(C, (d, h, f), (PW / 2) / math.tan(fov / 2), PW / 2, PH / 2)
        for L in self.grille:
            ligne3d(img, cam, L, (44, 42, 40), 1)
        points3d(img, cam, A['X'], A['col'], 1.6, dist, 3)
        for V in self.vols:
            for i, j in ARETES:
                ligne3d(img, cam, V[[i, j]], (120, 112, 104), 1)
        P = A['P']; k = A['t'] <= t
        ligne3d(img, cam, np.c_[P[:, :2], np.zeros(len(P))], (40, 38, 36), 1)            # ombre au sol
        ligne3d(img, cam, P, (95, 92, 88), 1)
        Pc, cap, nac, rol = pose(A, t)
        if k.sum() >= 1:
            ligne3d(img, cam, np.vstack([P[k], Pc]), ACCENT, 3)
        self._mobiles(img, cam, t, traine=True)
        # drone + pyramide de visée
        r, u, fw = repere(cap, nac, rol); Lp = self.rayon * 0.16
        th = math.tan(math.radians(A['hfov']) / 2); tv = th / A['aspect']
        coins = [Pc + Lp * (fw + sx * th * r + sy * tv * u) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        for q in coins:
            ligne3d(img, cam, [Pc, q], (235, 235, 235), 1)
        ligne3d(img, cam, coins + [coins[0]], (235, 235, 235), 2)
        ligne3d(img, cam, [Pc, [Pc[0], Pc[1], 0]], (90, 88, 84), 1)
        uv, z = cam.proj([Pc])
        if z[0] > 0:
            cv2.circle(img, tuple(np.round(uv[0] * 16).astype(int)), 16 * 7, (255, 255, 255), -1, cv2.LINE_AA, 4)
            cv2.circle(img, tuple(np.round(uv[0] * 16).astype(int)), 16 * 4, ACCENT, -1, cv2.LINE_AA, 4)
        return img

    def pov(self, t):
        A = self.A; img = np.full((PH, PW, 3), FOND, np.uint8)
        w, h = self.pov_w, self.pov_h; x0, y0 = (PW - w) // 2, (PH - h) // 2
        vue = self.fond[:h, :w].copy()
        Pc, cap, nac, rol = pose(A, t); r, u, f = repere(cap, nac, rol)
        cam = Camera(Pc, (r, u, f), (w / 2) / math.tan(math.radians(A['hfov']) / 2), w / 2, h / 2)
        for L in self.grille:
            ligne3d(vue, cam, L, (52, 50, 47), 1, pas=self.grille_pas / 4)
        points3d(vue, cam, A['X'], A['col'], 2.2, self.zmed, 6)
        for V in self.vols:
            for i, j in ARETES:
                ligne3d(vue, cam, V[[i, j]], (150, 140, 128), 1, pas=0.5)
        self._mobiles(vue, cam, t, ep=3)
        img[y0:y0 + h, x0:x0 + w] = vue
        return img


# ---------------------------------------------------------------- étiquettes (Pillow, accents) et mise en page
def police(taille):
    from PIL import ImageFont
    for n in ('segoeui.ttf', 'arial.ttf', 'DejaVuSans.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
              '/Library/Fonts/Arial.ttf'):
        for p in (n, os.path.join(os.environ.get('WINDIR', 'C:\\Windows'), 'Fonts', n)):
            try:
                return ImageFont.truetype(p, taille)
            except Exception:
                pass
    return ImageFont.load_default(taille)


def etiquette_cv(lignes, taille):
    """Sans Pillow : même pastille, texte OpenCV (sans accents, que la police d'OpenCV n'a pas)."""
    sans = lambda t: unicodedata.normalize('NFD', t).encode('ascii', 'ignore').decode().replace('×', 'x')
    lignes = [sans(t) for t in lignes]
    ech = [taille / 30.0, taille * 0.72 / 30.0]; ep = [2, 1]
    tailles = [cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, ech[min(i, 1)], ep[min(i, 1)]) for i, t in enumerate(lignes)]
    pad = int(taille * 0.45); gap = int(taille * 0.3)
    W = max(w for (w, h), b in tailles) + 2 * pad; H = sum(h + b for (w, h), b in tailles) + gap * (len(lignes) - 1) + 2 * pad
    im = np.zeros((H, W, 3), np.uint8); im[:] = (19, 17, 16)
    y = pad
    for i, (t, ((w, h), b)) in enumerate(zip(lignes, tailles)):
        y += h
        cv2.putText(im, t, (pad, y), cv2.FONT_HERSHEY_SIMPLEX, ech[min(i, 1)], (245, 245, 245) if i == 0 else (200, 194, 190),
                    ep[min(i, 1)], cv2.LINE_AA)
        y += b + gap
    return im, np.full((H, W, 1), 170 / 255, np.float32)


def etiquette(lignes, taille):
    """Pastille sombre semi-transparente → (image BGR, alpha 0..1) à coller une fois par image."""
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return etiquette_cv(lignes, taille)
    fo = [police(taille), police(int(taille * 0.72))]
    mesure = ImageDraw.Draw(Image.new('L', (1, 1)))
    bb = [mesure.textbbox((0, 0), s, font=fo[min(i, 1)]) for i, s in enumerate(lignes)]
    pad = int(taille * 0.45); gap = int(taille * 0.25)
    W = max(b[2] for b in bb) + 2 * pad; H = sum(b[3] for b in bb) + gap * (len(lignes) - 1) + 2 * pad
    im = Image.new('RGBA', (W, H), (0, 0, 0, 0)); dr = ImageDraw.Draw(im)
    dr.rounded_rectangle((0, 0, W - 1, H - 1), radius=int(taille * 0.4), fill=(16, 17, 19, 170))
    y = pad
    for i, s in enumerate(lignes):
        dr.text((pad, y - bb[i][1] + int(taille * 0.1)), s, font=fo[min(i, 1)],
                fill=(245, 245, 245, 255) if i == 0 else (190, 194, 200, 255))
        y += bb[i][3] + gap
    a = np.asarray(im); return a[:, :, 2::-1].copy(), (a[:, :, 3:4] / 255.0).astype(np.float32)


def coller(fond, et, x, y):
    im, al = et; h, w = im.shape[:2]
    h = min(h, fond.shape[0] - y); w = min(w, fond.shape[1] - x)
    if h <= 0 or w <= 0:
        return
    zone = fond[y:y + h, x:x + w]
    zone[:] = (zone * (1 - al[:h, :w]) + im[:h, :w] * al[:h, :w]).astype(np.uint8)


class Mise:
    """Ordinateur : 2×2 en 1920×1080. Téléphone : 4 bandes 1080×480 (vue 16:9 recadrée au centre en 2,25:1)."""

    def __init__(self, titres, nom):
        self.o_et = [etiquette(t, 24) for t in titres]
        self.t_et = [etiquette(t, 30) for t in titres]
        self.o_nom = etiquette([nom], 20)
        hc = int(round(PW / (1080 / 480)))
        self.crop = ((PH - hc) // 2, (PH - hc) // 2 + hc)

    def ordinateur(self, vues, t):
        out = np.empty((1080, 1920, 3), np.uint8)
        for i, v in enumerate(vues):
            x, y = (i % 2) * 960, (i // 2) * 540
            out[y:y + 540, x:x + 960] = cv2.resize(v, (960, 540), interpolation=cv2.INTER_LINEAR)
            coller(out, self.o_et[i], x + 16, y + 14)
        out[538:542, :] = 8; out[:, 958:962] = 8
        cv2.putText(out, mmss(t), (1920 - 150, 1080 - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (235, 235, 235), 2, cv2.LINE_AA)
        return out

    def telephone(self, vues, t):
        out = np.empty((1920, 1080, 3), np.uint8); a, b = self.crop
        for i, v in enumerate(vues):
            y = i * 480
            out[y:y + 480] = cv2.resize(v[a:b], (1080, 480), interpolation=cv2.INTER_LINEAR)
            coller(out, self.t_et[i], 18, y + 16)
            if i:
                out[y - 2:y + 2] = 8
        cv2.putText(out, mmss(t), (1080 - 160, 1920 - 26), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (235, 235, 235), 2, cv2.LINE_AA)
        return out


_NVENC = None


def nvenc():
    """Encodeur H.264 de la carte NVIDIA, s'il marche vraiment (essai d'une image)."""
    global _NVENC
    if _NVENC is None:
        try:
            r = subprocess.run([ffmpeg_exe(), '-v', 'error', '-f', 'lavfi', '-i', 'color=s=256x256:d=0.2', '-c:v', 'h264_nvenc',
                                '-f', 'null', '-'], capture_output=True, timeout=30)
            _NVENC = r.returncode == 0
        except Exception:
            _NVENC = False
        print("encodage : " + ("carte graphique NVIDIA (h264_nvenc)" if _NVENC else "processeur (libx264)"), flush=True)
    return _NVENC


def encodeur(chemin, W, H, fps, son=None):
    cmd = [ffmpeg_exe(), '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', str(fps), '-i', '-']
    if son:
        cmd += ['-ss', f"{son['debut']:.3f}", '-i', son['fichier'], '-map', '0:v', '-map', '1:a?',
                '-af', f"atempo={son['vitesse']:.5f}", '-c:a', 'aac', '-b:a', '160k', '-shortest']
    cmd += (['-c:v', 'h264_nvenc', '-preset', 'p4', '-rc', 'vbr', '-cq', '22', '-b:v', '0'] if nvenc() else
            ['-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20']) + ['-pix_fmt', 'yuv420p', '-movflags', '+faststart', chemin]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


# ---------------------------------------------------------------- choix de l'analyse
def choisir_analyse():
    base = os.environ.get('V2D_ANALYSES') or os.path.join(os.path.dirname(ICI), 'analyses')
    L = []
    for s in os.listdir(base) if os.path.isdir(base) else []:
        m = os.path.join(base, s, 'viewer', 'data', 'meta.json')
        if os.path.exists(m):
            try:
                nom = json.load(open(m, encoding='utf-8')).get('name') or s
            except Exception:
                nom = s
            L.append((os.path.getmtime(m), nom, os.path.join(base, s)))
    if not L:
        raise SystemExit("Aucune analyse trouvée dans " + base)
    L.sort(reverse=True)
    print("\nAnalyses (la plus récente en premier) :")
    for i, (_, nom, _) in enumerate(L, 1):
        print(f"  {i:2d}. {nom}")
    while True:
        r = input("Numéro de l'analyse : ").strip()
        if r.isdigit() and 1 <= int(r) <= len(L):
            return L[int(r) - 1][2]


# ---------------------------------------------------------------- programme
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('analyse', nargs='?', help="dossier analyses/<slug>")
    ap.add_argument('--choisir', action='store_true', help="liste les analyses et demande laquelle")
    ap.add_argument('--reel', help="vidéo du vol réel (fichier du drone) ; absente : panneau « pas de vidéo »")
    ap.add_argument('--decalage-reel', type=float, help="seconde de la vidéo réelle qui correspond au début (du plan, ou du vol simulé)")
    ap.add_argument('--vitesse-reel', type=float, help="secondes réelles par seconde de référence (1,2 = vol réel plus lent)")
    ap.add_argument('--journal', help="résultat du calage par le journal de vol (JSON : decalage, vitesse, ecart_m…), affiné par l'image")
    ap.add_argument('--chercher-dans', help="limiter la synchro à une partie de la vidéo réelle, ex. 1:10-3:30")
    ap.add_argument('--images', help="dossier des vues filmées par la page Carte (cam_00000.jpg, v3d_00000.jpg + temps.json)")
    ap.add_argument('--recon', help="vidéo à utiliser à la place de la reconstitution calculée (capture d'écran)")
    ap.add_argument('--pov', help="vidéo à utiliser à la place de la vue drone calculée (capture d'écran)")
    ap.add_argument('--orbite', type=float, default=20.0, help="tour de la caméra de la reconstitution, en degrés (0 = fixe)")
    ap.add_argument('--son', choices=['aucun', 'reel'], default='aucun', help="bande son : aucune ou celle du vol réel")
    ap.add_argument('--format', choices=['les-deux', 'ordinateur', 'telephone'], default='les-deux')
    ap.add_argument('--fps', type=int, default=30)
    ap.add_argument('--out', help="dossier de sortie (défaut : analyses/<slug>/montage)")
    ap.add_argument('--essai', type=float, help="ne rend que N secondes (pour vérifier vite)")
    ap.add_argument('--pas-ouvrir', action='store_true', help="ne pas ouvrir le dossier à la fin")
    a = ap.parse_args()
    dossier = choisir_analyse() if (a.choisir or not a.analyse) else a.analyse
    A = charger_analyse(dossier)
    # vidéos manquantes → montage quand même, avec un panneau « indisponible »
    film_ok = bool(A['video']) and os.path.exists(A['video'])
    reel_ok = bool(a.reel) and os.path.exists(a.reel)
    if not film_ok:
        print("plan d'origine absent (extrait.mp4) : panneau « indisponible » à sa place", flush=True)
    if not reel_ok:
        print("pas de vidéo du vol réel : panneau « pas de vidéo » à sa place, sans synchro", flush=True)
    duree_plan = float(A['t'][-1]) + 1.0 / max(1.0, float(A['meta'].get('fps', 10) or 10))
    if film_ok:
        duree_plan = min(duree_plan, duree_video(A['video']) - A['video_offset'])
    print(f"« {A['nom']} » : plan de {duree_plan:.1f} s, champ {A['hfov']:.0f}°", flush=True)

    # ---- horloge : celle du plan (vues 3D calculées ici) ou celle du vol simulé de la page Carte (vues filmées)
    carte = None
    if a.images:
        carte = json.load(open(os.path.join(a.images, 'temps.json'), encoding='utf-8'))
        a.fps = int(carte.get('fps', 30))
        n_img = len(carte['film'])
        motif = lambda v, i0=0: ['-framerate', str(a.fps), '-start_number', str(i0), '-i', os.path.join(a.images, v + '_%05d.jpg')]
        # la vidéo couvre tout le plan, de sa 1re à sa dernière image (sans élan ni sortie) : le film en entier, la vue 3D
        # et le vol réel en entier à vitesse réelle. Mission à la vitesse du film → durée de l'extrait ; mission plus lente → film
        # ralenti d'autant (sinon la vidéo s'arrêterait avant la fin du vol)
        idx = [i for i, x in enumerate(carte['film']) if x is not None]
        i0 = idx[0] if idx else 0
        n_plan = (idx[-1] - i0 + 1) if idx else n_img
        duree = min(n_plan, n_img - i0) / a.fps
        if duree > duree_plan * 1.05:
            print(f"mission plus lente que le film (×{duree / duree_plan:.2f}) : la vidéo dure le vol ({duree:.1f} s), "
                  f"le film est ralenti pour rester calé", flush=True)
        vit = (1.0, 1.0)                  # vol réel à vitesse réelle
        def faire_refs():                 # calculées seulement sans journal de vol (analyse d'image = lent)
            if not reel_ok:
                return []
            print("synchro par l'image (pas de journal de vol) : mouvement de la vue drone filmée…", flush=True)
            r = [("la vue drone filmée", mouvement(motif('cam', i0)))]
            if film_ok:
                r.append(("le plan d'origine", film_sur_horloge(mouvement(entree_fichier(A['video'], A['video_offset'], duree_plan)),
                                                                 carte['film'][i0:], a.fps)))
            return r
        print(f"vues filmées sur la carte : {n_img} images, vol simulé de {duree:.1f} s ({carte.get('decor', 'carte 3D')})", flush=True)
    else:
        duree = duree_plan
        vit = (0.6, 1.65)
        def faire_refs():
            if not (reel_ok and film_ok):
                return []
            print("synchro par l'image (pas de journal de vol) : mouvement du plan d'origine…", flush=True)
            return [("le plan d'origine", mouvement(entree_fichier(A['video'], A['video_offset'], duree_plan)))]

    # ---- synchro du vol réel
    v = a.vitesse_reel; o = a.decalage_reel
    if not reel_ok:
        o, v = 0.0, 1.0
    J = json.load(open(a.journal, encoding='utf-8')) if a.journal and os.path.exists(a.journal) else None
    if J and o is None and v is None:
        vid = J.get('video', {})
        print(f"journal de vol : passage filmé à {int(vid.get('debut', 0) // 60):02d}:{int(vid.get('debut', 0) % 60):02d} "
              f"({vid.get('duree', 0):.0f} s) ; mission à {J['decalage']:.2f} s de la vidéo, ×{J['vitesse']:.2f}, "
              f"écart médian {J['ecart_m']:.1f} m", flush=True)
        # les points du journal suffisent (début de la vidéo = repère « Video Start ») ; pas d'analyse d'image
        o, v = J['decalage'], J['vitesse']
        print(f"synchro retenue (journal de vol) : la mission démarre à {o:.2f} s de la vidéo, vitesse ×{v:.2f}"
              + (" — DOUTEUSE : écart au tracé élevé" if J['ecart_m'] > 6 else " — fiable"), flush=True)
    refs = faire_refs() if (v is None or o is None) else []
    if (v is None or o is None) and not refs:
        raise SystemExit("Synchro impossible sans plan d'origine ni journal de vol : indique le début à la main.")
    if v is None or o is None:
        fen = None
        if a.chercher_dans:
            x, y = a.chercher_dans.split('-')
            lt = lambda s: sum(float(p) * 60 ** i for i, p in enumerate(reversed(s.replace(',', '.').split(':'))))
            fen = (lt(x), lt(y))
        S = synchro_auto(refs, a.reel, fen, o, vit)
        if S is None:
            raise SystemExit("Synchro impossible (vidéo trop courte ?) : indique le début à la main.")
        if v is not None:
            S['vitesse'] = v
        o = S['decalage'] if o is None else o; v = S['vitesse'] if v is None else v
        if carte and a.vitesse_reel is None:
            v = 1.0
        fiable = S['score'] >= 0.45 and S['score'] - S['second'] >= 0.08
        print(f"synchro retenue ({S['reference']}) : début à {mmss(o)} dans le vol réel, vitesse ×{v:.2f} "
              f"(ressemblance {S['score']:.2f}, autre candidat {S['second']:.2f}) — "
              + ("fiable" if fiable else "DOUTEUSE : vérifie la vidéo, et au besoin indique le début à la main"), flush=True)
    if reel_ok:
        t0r = o + v * ((i0 / a.fps) if carte else 0.0)
        print(f"vol réel : de {t0r:.2f} s à {t0r + v * duree:.2f} s de {os.path.basename(a.reel)}, lu à ×{v:.2f}", flush=True)

    vr = "pas de vidéo" if not reel_ok else "drone" + (f" · accéléré ×{v:.2f}".replace('.', ',') if v > 1.02 else
                    f" · ralenti ×{v:.2f}".replace('.', ',') if v < 0.98 else " · vitesse réelle")
    if carte:
        titres = [["Plan d'origine", A['nom']], ["Reconstitution 3D", carte.get('recon', 'tracé sur la carte')],
                  ["Vue drone", carte.get('decor', 'carte 3D')], ["Vol réel", vr]]
    else:
        titres = [["Plan d'origine", A['nom']], ["Reconstitution 3D", "trajet analysé"], ["Vue drone", "dans le logiciel"], ["Vol réel", vr]]
    mise = Mise(titres, A['nom'])
    sortie = a.out or os.path.join(dossier, 'montage'); os.makedirs(sortie, exist_ok=True)
    base = nom_fichier(A['nom'])
    T = min(duree, a.essai) if a.essai else duree
    n = int(round(T * a.fps))
    t_son = o + v * ((i0 / a.fps) if carte else 0.0)
    son = dict(fichier=a.reel, debut=t_son, vitesse=1 / v) if reel_ok and a.son == 'reel' and t_son >= 0 and 0.5 <= 1 / v <= 2 else None
    enc = {}
    if a.format in ('les-deux', 'ordinateur'):
        enc['ordinateur'] = encodeur(os.path.join(sortie, base + '_ordinateur.part.mp4'), 1920, 1080, a.fps, son)
    if a.format in ('les-deux', 'telephone'):
        enc['telephone'] = encodeur(os.path.join(sortie, base + '_telephone.part.mp4'), 1080, 1920, a.fps, son)
    t_dep = (i0 / a.fps) if carte else 0.0                  # moment de la mission où commence la vidéo
    reel = Lecteur(a.reel, o + v * t_dep, v, a.fps, T) if reel_ok else Fixe("Pas de vidéo du vol réel")
    if carte:
        film = LecteurTemps(A['video'], A['video_offset'], duree_plan) if film_ok else Fixe("Plan d'origine indisponible")
        lrec = Lecteur(None, 0, 1.0, a.fps, T, entree=motif('v3d', i0))
        lpov = Lecteur(None, 0, 1.0, a.fps, T, entree=motif('cam', i0))
        R = None
    else:
        film = Lecteur(A['video'], A['video_offset'], 1.0, a.fps, T) if film_ok else Fixe("Plan d'origine indisponible")
        lrec = Lecteur(a.recon, 0, 1.0, a.fps, T) if a.recon else None
        lpov = Lecteur(a.pov, 0, 1.0, a.fps, T) if a.pov else None
        R = Rendu(A, a.orbite) if not (lrec and lpov) else None
    t0 = time.time()
    try:
        for i in range(n):
            t = i / a.fps
            vf = film.au(carte['film'][min(i0 + i, n_img - 1)]) if carte and film_ok else film.suivante()
            vues = [vf, lrec.suivante() if lrec else R.recon(t, duree), lpov.suivante() if lpov else R.pov(t), reel.suivante()]
            for k, p in enc.items():
                p.stdin.write((mise.ordinateur if k == 'ordinateur' else mise.telephone)(vues, t).tobytes())
            if i % (a.fps * 5) == 0 or i == n - 1:
                el = time.time() - t0
                print(f"montage : image {i + 1}/{n} (reste ~{el / (i + 1) * (n - i - 1):.0f} s)", flush=True)
    finally:
        for L in (film, reel, lrec, lpov):
            if L:
                L.fermer()
        for p in enc.values():
            p.stdin.close(); p.wait()
    for k, p in enc.items():
        if p.returncode != 0:
            raise SystemExit(f"l'encodage de la vidéo {k} a échoué")
        os.replace(os.path.join(sortie, f"{base}_{k}.part.mp4"), os.path.join(sortie, f"{base}_{k}.mp4"))
        print("→", os.path.join(sortie, f"{base}_{k}.mp4"), flush=True)
    json.dump(dict(analyse=os.path.basename(os.path.normpath(dossier)), reel=os.path.basename(a.reel) if reel_ok else None, plan_origine=film_ok, horloge='vol simulé' if carte else 'plan',
                   decalage_reel=round(o, 3), vitesse_reel=round(v, 4), duree=round(T, 2),
                   fichiers=[f"{base}_{k}.mp4" for k in enc]),
              open(os.path.join(sortie, 'synchro.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    if os.name == 'nt' and not a.essai and not a.pas_ouvrir:
        try:
            os.startfile(sortie)
        except Exception:
            pass


if __name__ == '__main__':
    main()
