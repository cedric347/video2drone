"""
Mode « suivi du sujet » : pour les plans qui suivent une personne.
Métrique sans reconstruction 3D complète :
  - distance caméra-sujet = focale × taille du personnage / taille de sa boîte (debout : hauteur ; allongé : longueur)
  - orientation du sol    = ligne d'horizon quand elle est nette (ciel clair et lisse au-dessus),
                            sinon plan du sol vu par le défilement des points (homographie) : vues plongeantes, drone
  - hauteur caméra        = pieds du sujet posés sur ce sol
  - déplacement caméra    = points du sol projetés sur le sol, recalés d'une image à l'autre (rotation + translation)
"""
import numpy as np, cv2
from scipy.signal import savgol_filter, medfilt


def horizon(frame, mob, box, step=4):
    """Ligne d'horizon y = a·(x - cx) + b (pixels). None si introuvable ou douteuse
    (une ligne blanche de route ou le bord d'un trottoir ne doivent pas passer pour l'horizon)."""
    y0, y1, x0, x1 = box
    g = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 3)
    drop = g[:-8] - g[8:]                      # clair au-dessus, sombre en dessous
    cols, rows = [], []
    for x in range(x0 + 4, x1 - 4, step):
        if any(bx - 6 <= x <= bx + bw + 6 for bx, by, bw, bh in mob):
            continue
        lo, hi = y0 + int(0.05 * (y1 - y0)), y0 + int(0.8 * (y1 - y0))
        col = drop[lo:hi, x]
        k = int(np.argmax(col))
        if col[k] > 12:
            cols.append(x); rows.append(lo + k + 4)
    if len(cols) < 15:
        return None
    cols, rows = np.array(cols, float), np.array(rows, float)
    best = None; rng = np.random.default_rng(0)
    for _ in range(200):
        i, j = rng.choice(len(cols), 2, replace=False)
        if cols[i] == cols[j]:
            continue
        a = (rows[j] - rows[i]) / (cols[j] - cols[i])
        if abs(a) > 0.35:
            continue
        b = rows[i] - a * cols[i]
        inl = np.abs(rows - (a * cols + b)) < 4
        if best is None or inl.sum() > best[0]:
            best = (inl.sum(), inl)
    if best is None or best[0] < 0.45 * len(cols):
        return None
    inl = best[1]
    a, b = np.polyfit(cols[inl], rows[inl], 1)
    cx = (x0 + x1) / 2
    # contrôle « ciel » : au-dessus de la ligne plus clair et plus lisse qu'en dessous
    H, W = g.shape
    yy, xx = np.mgrid[y0:y1:6, x0:x1:6]
    line = a * xx + b
    above = (yy < line - 6) & (yy > line - 0.25 * (y1 - y0)); below = (yy > line + 6) & (yy < line + 0.25 * (y1 - y0))
    if above.sum() < 40 or below.sum() < 40:
        return None
    gy = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)) + np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3))
    ga, gb = g[yy, xx], gy[yy, xx]
    if ga[above].mean() < ga[below].mean() + 15 or gb[above].mean() > 1.5 * gb[below].mean():
        return None
    return float(a), float(a * cx + b)


def normal_from_horizon(a, yh, f, cx, cy):
    """Normale « haut » du sol dans le repère caméra (x droite, y bas, z avant)."""
    Ki = lambda u, v: np.array([(u - cx) / f, (v - cy) / f, 1.0])
    r1, r2 = Ki(cx - 100, yh - 100 * a), Ki(cx + 100, yh + 100 * a)
    n = np.cross(r1, r2); n /= np.linalg.norm(n)
    return -n if n[1] > 0 else n


def normal_from_homography(tracks, by, i, j, mob, K, n_prev=None):
    """Plan dominant vu entre les images i et j (le sol quand la caméra plonge). None si mouvement trop faible."""
    common = set(by.get(i, [])) & set(by.get(j, []))
    p0, p1 = [], []
    for t in common:
        u1, v1 = tracks[t][j]
        if any(bx <= u1 <= bx + bw and by_ <= v1 <= by_ + bh for bx, by_, bw, bh in mob.get(j, [])):
            continue
        p0.append(tracks[t][i]); p1.append(tracks[t][j])
    if len(p0) < 30:
        return None
    p0, p1 = np.float32(p0), np.float32(p1)
    if np.median(np.linalg.norm(p1 - p0, axis=1)) < 8:
        return None
    Hm, inl = cv2.findHomography(p0, p1, cv2.RANSAC, 2.0)
    if Hm is None or inl.mean() < 0.6:
        return None
    _, Rs, ts, ns = cv2.decomposeHomographyMat(Hm, K)
    Ki = np.linalg.inv(K); rays = (Ki @ np.c_[p0[inl.ravel() > 0], np.ones(int(inl.sum()))].T)
    cand = []
    for t, nv in zip(ts, ns):
        nv = nv.ravel()
        if nv[1] < 0.2 or np.linalg.norm(t) < 0.02 or (nv @ rays > 0).mean() < 0.9:
            continue
        cand.append(-nv / np.linalg.norm(nv))           # OpenCV : normale vers le plan → on la retourne vers le haut
    if not cand:
        return None
    if n_prev is not None:
        return max(cand, key=lambda c: c @ n_prev)
    return min(cand, key=lambda c: c[1])                  # la plus « verticale » dans l'image


def fill(v, valid, win=9):
    """Interpole les trous et lisse."""
    v = np.asarray(v, float).copy(); idx = np.arange(len(v))
    if valid.sum() < 2:
        return v if valid.sum() == 0 else np.full(len(v), v[valid][0])
    v[~valid] = np.interp(idx[~valid], idx[valid], v[valid])
    w = min(win, len(v) // 2 * 2 - 1)
    return savgol_filter(v, w, 2) if w >= 5 else v


def level_axes(nv):
    """Axes (droite, avant) horizontaux liés à la caméra, valables même en vue plongeante."""
    ez, ey = np.array([0, 0, 1.0]), np.array([0, 1.0, 0])
    fw = (ez - ey) - ((ez - ey) @ nv) * nv; fw /= np.linalg.norm(fw)
    rt = np.cross(fw, nv)
    return rt, fw


def run(frames, times, tracks, sbox, mob, box, f, person_h=1.75, log=print, others=None):
    """sbox : {image: (x, y, w, h)} du sujet (seulement quand il est visible).
    Renvoie trajectoire caméra + sujet + autres objets posés au sol, en mètres (repère : départ, y = regard initial)."""
    n = len(frames); y0, y1, x0, x1 = box; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]]); Ki = np.linalg.inv(K)
    by = {}
    for t, o in enumerate(tracks):
        for fr in o:
            by.setdefault(fr, []).append(t)
    # 1. orientation du sol : horizon si net, sinon homographie du sol
    hz = [horizon(frames[i], mob.get(i, []), box) for i in range(n)]
    ok_h = np.array([h is not None for h in hz])
    pitch = np.full(n, np.nan); roll = np.full(n, np.nan); src_plane = np.zeros(n, bool)
    for i in range(n):
        if hz[i] is not None:
            nv = normal_from_horizon(hz[i][0], hz[i][1], f, cx, cy)
            pitch[i] = np.degrees(np.arcsin(nv[2])); roll[i] = np.degrees(np.arctan2(nv[0], -nv[1]))
    n_prev = None
    for i in range(0, n, 2):
        if ok_h[i]:
            continue
        for k in (4, 6, 9):
            j = min(n - 1, i + k)
            if j <= i:
                break
            nv = normal_from_homography(tracks, by, i, j, mob, K, n_prev)
            if nv is not None:
                n_prev = nv
                pitch[i] = np.degrees(np.arcsin(nv[2])); roll[i] = np.degrees(np.arctan2(nv[0], -nv[1])); src_plane[i] = True
                break
    vp = np.isfinite(pitch)
    if vp.sum() < 2:
        pitch[:] = -5.0; roll[:] = 0.0; vp[:] = True
    pitch = fill(medfilt(fill(pitch, vp, 3), 9), np.ones(n, bool), 15)
    roll = fill(medfilt(fill(roll, vp, 3), 9), np.ones(n, bool), 15)
    NV = []
    for i in range(n):
        p, r = np.radians(pitch[i]), np.radians(roll[i])
        NV.append(np.array([np.sin(r) * np.cos(p), -np.cos(r) * np.cos(p), np.sin(p)]))
    NV = np.array(NV)
    # 2. distance et hauteur à partir du sujet (pieds posés sur le sol)
    D = np.full(n, np.nan); Hc = np.full(n, np.nan); alpha = np.full(n, np.nan)
    for i, (x, y, w, h) in sbox.items():
        if i >= n:
            continue
        inside = (y > y0 + 3) and (y + h < y1 - 3) and (x > x0 + 3) and (x + w < x1 - 3)
        alpha[i] = np.degrees(np.arctan((x + w / 2 - cx) / f))
        size = w if w > 1.3 * h else h                                     # allongé : la longueur du corps
        if not inside or size < 20:
            continue
        Z = f * person_h / size                                            # profondeur du sujet
        lying = w > 1.3 * h
        foot = np.array([x + w / 2, y + h / 2 if lying else y + h, 1.0])
        P = Z * (Ki @ foot)
        hc = -P @ NV[i]
        rt, fw = level_axes(NV[i])
        D[i] = float(np.hypot(P @ rt, P @ fw)); Hc[i] = hc
    vD, vH, vA = np.isfinite(D), np.isfinite(Hc) & (Hc > 0.2) & (Hc < 150), np.isfinite(alpha)
    def robust(v, valid, k, win):
        v = fill(v, valid, 3)
        return fill(medfilt(v, k), np.ones(len(v), bool), win)
    if vH.sum() < 3:
        Hc[:] = 1.6; vH[:] = True; log("  hauteur caméra : pas mesurable, supposée 1,6 m")
    D = robust(D, vD, 9, 15) if vD.sum() >= 2 else np.full(n, 5.0)
    Hc = np.clip(robust(Hc, vH, 15, 25), 0.3, 150.0); alpha = fill(alpha, vA, 9)
    # 3. odométrie sur le sol : points du sol projetés, recalés d'une image à l'autre
    def ground(i, u, v):
        r = Ki @ np.array([u, v, 1.0]); den = -(r @ NV[i])
        if den <= 0.02:
            return None
        P = Hc[i] * r / den
        rt, fw = level_axes(NV[i])
        return np.array([P @ rt, P @ fw])
    pos = np.zeros((n, 2)); yaw = np.zeros(n); spd = np.zeros(n); inc = np.full((n, 2), np.nan); dyw = np.full(n, np.nan)
    lim = 40 + 3 * float(np.median(Hc))
    for i in range(1, n):
        common = set(by.get(i - 1, [])) & set(by.get(i, []))
        far, g0s, g1s = [], [], []
        for t in common:
            (u0, v0), (u1, v1) = tracks[t][i - 1], tracks[t][i]
            if any(bx <= u1 <= bx + bw and by_ <= v1 <= by_ + bh for bx, by_, bw, bh in mob.get(i, [])):
                continue
            g0, g1 = ground(i - 1, u0, v0), ground(i, u1, v1)
            if g0 is not None and g1 is not None and g0[1] < lim and np.hypot(*g0) < lim:
                g0s.append(g0); g1s.append(g1)
            elif g1 is None:
                far.append(np.degrees(np.arctan((u1 - cx) / f) - np.arctan((u0 - cx) / f)))
        if len(far) >= 5:
            dyw[i] = -np.median(far)                                     # le décor glisse à gauche → la caméra tourne à droite
        if len(g0s) >= 8:
            A, inl = cv2.estimateAffinePartial2D(np.float32(g0s), np.float32(g1s), method=cv2.RANSAC,
                                                 ransacReprojThreshold=0.05 * float(np.median(Hc)) + 0.05)
            if A is not None and abs(np.hypot(A[0, 0], A[1, 0]) - 1) < 0.25 and inl.mean() > 0.4:
                Rm = A[:, :2] / np.hypot(A[0, 0], A[1, 0])
                if not np.isfinite(dyw[i]):
                    dyw[i] = np.degrees(np.arctan2(Rm[1, 0], Rm[0, 0]))    # rotation des points = -rotation caméra (axes : droite, avant)
                inc[i] = -Rm.T @ A[:, 2]                                   # mouvement caméra dans son repère (droite, avant)
    # filtrage robuste des incréments : vitesses impossibles et écarts au voisinage remplacés
    dt = np.maximum(np.diff(times, prepend=times[0] - 1 / 12), 1e-3)
    v = inc / dt[:, None]
    vmax = 12 + 0.5 * float(np.median(Hc))
    ok = np.isfinite(v).all(1) & (np.hypot(v[:, 0], v[:, 1]) < vmax)
    for k in range(2):
        col = v[:, k].copy(); col[~ok] = np.nan
        med = np.array([np.nanmedian(col[max(0, i - 6):i + 7]) if np.isfinite(col[max(0, i - 6):i + 7]).any() else np.nan for i in range(n)])
        mad = np.nanmedian(np.abs(col - med)) + 0.3
        ok &= ~(np.abs(col - med) > 4 * mad)
    idx = np.arange(n)
    for k in range(2):
        v[:, k] = np.interp(idx, idx[ok], v[ok, k]) if ok.sum() >= 2 else 0.0
    v = savgol_filter(v, min(25, n // 2 * 2 - 1), 2, axis=0)
    dyw = np.where(np.isfinite(dyw) & (np.abs(dyw) < 8), dyw, 0.0)
    yaw = np.cumsum(medfilt(dyw, 5))
    for i in range(1, n):
        th = np.radians(yaw[i]); d = v[i] * dt[i]
        pos[i] = pos[i - 1] + np.array([d[0] * np.cos(th) + d[1] * np.sin(th), -d[0] * np.sin(th) + d[1] * np.cos(th)])
        spd[i] = np.hypot(*v[i])
    w = min(25, n // 2 * 2 - 1)
    pos = savgol_filter(pos, w, 2, axis=0); yaw = savgol_filter(yaw, w, 2)
    # 4. sujet : devant la caméra, à la distance D, décalé de alpha
    brg = np.radians(yaw + alpha)
    subj = pos + np.c_[D * np.sin(brg), D * np.cos(brg)]
    # 5. autres objets (voitures…) : bas de la boîte posé sur le sol
    placed = []
    for o in (others or []):
        pts = []
        for fr, (x, y, w, h) in zip(o['f'], o['b']):
            if fr >= n or y + h >= y1 - 3:
                continue
            g = ground(fr, x + w / 2, y + h)
            if g is None or np.hypot(*g) > lim:
                continue
            th = np.radians(yaw[fr])
            pts.append((fr, pos[fr] + np.array([g[0] * np.cos(th) + g[1] * np.sin(th), -g[0] * np.sin(th) + g[1] * np.cos(th)])))
        if len(pts) >= 3:
            placed.append(dict(o, pts=pts))
    log(f"mode suivi du sujet : horizon net {ok_h.mean():.0%} des images, sol vu par défilement {src_plane.mean() * 2:.0%}, "
        f"recalage du sol fiable {ok.mean():.0%}, distance au sujet {np.nanmin(D):.1f}–{np.nanmax(D):.1f} m, "
        f"hauteur caméra {np.median(Hc):.1f} m, vitesse médiane {np.median(spd[spd > 0]) if (spd > 0).any() else 0:.1f} m/s")
    return dict(pos=pos, z=Hc, yaw=yaw, pitch=pitch, roll=roll, D=D, alpha=alpha, subj=subj, ok_h=ok_h, others=placed)
