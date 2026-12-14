#!/usr/bin/env python3
"""
drone_path.py — reconstruit la trajectoire 3D d'une caméra à partir d'une vidéo
(plan de drone, de grue, de Steadicam…) et l'exporte en mission Litchi (CSV).

Méthode (structure-from-motion monoculaire) :
  1. suivi de points (KLT, contrôle aller-retour + RANSAC)
  2. initialisation sur deux images clés (matrice essentielle)
  3. ajout incrémental des images clés (PnP) + triangulation ; si trop peu de points
     connus (rotation rapide), rotation par homographie et translation prolongée
  4. ajustement de faisceaux (focale estimée en même temps)
  5. recalage de toutes les images, lissage
  6. verticale : lignes verticales (début du plan) + plan du sol (fin du plan),
     dérive d'orientation corrigée progressivement entre les deux ; mise à l'échelle
  7. export : trajectoire JSON + nuage de points + CSV Litchi (+ KML)

Usage :
  python drone_path.py video.mp4 --start 54 --end 72 --out sortie/
  python drone_path.py images.mjpeg --fps 12 --out sortie/   (JPEG concaténés)
  python drone_path.py images.mjpeg --fps 12 --out sortie/ --reuse --end-alt 9
      (--reuse : repart de sortie/recon.npz sans refaire la reconstruction)
Options : --lat/--lon (point de décollage), --heading (cap initial),
  --end-alt / --start-alt (hauteur de la caméra au-dessus du sol, en m) ou --scale,
  --min-alt, --waypoint-spacing (m), --time-scale (>1 = vol plus lent), --hfov (départ).

Une vidéo ne contient ni échelle absolue ni position GPS : le tracé est relatif,
l'échelle et l'ancrage se règlent avec les options ci-dessus.
Dépendances : opencv-contrib-python, numpy, scipy.
"""
import argparse, json, math, os, sys, time
import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.signal import savgol_filter

# ----------------------------------------------------------------------------
# Lecture
# ----------------------------------------------------------------------------

def read_mjpeg(path):
    """JPEG concaténés. Une image commence par FF D8 FF, avec ou sans en-tête JFIF (FF E0) : ffmpeg l'omet quand
    la vidéo est en couleurs « limitées » (vidéos de téléphone, exports CapCut, copies DJI Fly).
    On coupe où une image finit (FF D9) et où la suivante commence aussitôt (FF D8 FF)."""
    data = open(path, 'rb').read()
    soi, eoi = b'\xff\xd8\xff', b'\xff\xd9'
    starts = [0] if data.startswith(soi) else []
    i = data.find(eoi + soi)
    while i != -1:
        starts.append(i + 2)
        i = data.find(eoi + soi, i + 2)
    if not starts:
        starts = [data.find(soi)] if data.find(soi) >= 0 else []
    starts.append(len(data))
    frames = []
    for a, b in zip(starts[:-1], starts[1:]):
        img = cv2.imdecode(np.frombuffer(data[a:b], np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            frames.append(img)
    return frames


def read_video(path, start, end, fps_out):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(fps / fps_out)))
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000.0)
    frames, k = [], 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if end is not None and t > end:
            break
        if k % step == 0:
            frames.append(img)
        k += 1
    return frames, fps / step


def resize_max(frames, max_w):
    h, w = frames[0].shape[:2]
    if w <= max_w:
        return frames
    s = max_w / w
    return [cv2.resize(f, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA) for f in frames]


def detect_letterbox(frames, thr=18):
    """Bandes noires (cinémascope) : renvoie (y0, y1, x0, x1) de l'image utile."""
    sample = frames[:: max(1, len(frames) // 20)]
    g = np.mean([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in sample], axis=0)
    rows = g.max(axis=1)
    cols = g.max(axis=0)
    ys = np.where(rows > thr)[0]
    xs = np.where(cols > thr)[0]
    H, W = g.shape
    y0, y1 = (ys[0], ys[-1] + 1) if len(ys) else (0, H)
    x0, x1 = (xs[0], xs[-1] + 1) if len(xs) else (0, W)
    return int(y0), int(y1), int(x0), int(x1)

# ----------------------------------------------------------------------------
# Suivi de points
# ----------------------------------------------------------------------------

def track_points(grays, mask, max_corners=2000, min_dist=10):
    lk = dict(winSize=(21, 21), maxLevel=4,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 0.01))
    n = len(grays)
    obs = []          # liste de dict {frame: (x, y)}
    active_ids = []
    active_pts = np.zeros((0, 2), np.float32)

    def detect(img, existing):
        m = mask.copy()
        for x, y in existing:
            cv2.circle(m, (int(x), int(y)), min_dist, 0, -1)
        need = max_corners - len(existing)
        if need < 50:
            return np.zeros((0, 2), np.float32)
        p = cv2.goodFeaturesToTrack(img, need, 0.003, min_dist, mask=m, blockSize=7)
        return np.zeros((0, 2), np.float32) if p is None else p.reshape(-1, 2)

    new = detect(grays[0], active_pts)
    for p in new:
        obs.append({0: (float(p[0]), float(p[1]))})
        active_ids.append(len(obs) - 1)
    active_pts = new.astype(np.float32)

    H, W = mask.shape
    for i in range(1, n):
        if len(active_pts):
            p1, st, _ = cv2.calcOpticalFlowPyrLK(grays[i - 1], grays[i], active_pts, None, **lk)
            p0r, st2, _ = cv2.calcOpticalFlowPyrLK(grays[i], grays[i - 1], p1, None, **lk)
            fb = np.linalg.norm(active_pts - p0r, axis=1)
            good = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < 0.8)
            xi = np.clip(p1[:, 0].astype(int), 0, W - 1)
            yi = np.clip(p1[:, 1].astype(int), 0, H - 1)
            good &= mask[yi, xi] > 0
            idx = np.where(good)[0]
            if len(idx) >= 12:
                F, inl = cv2.findFundamentalMat(active_pts[idx], p1[idx], cv2.FM_RANSAC, 1.0, 0.999)
                if inl is not None:
                    keep = np.zeros(len(active_pts), bool)
                    keep[idx[inl.ravel() == 1]] = True
                    good = keep
            ids2, pts2 = [], []
            for k in np.where(good)[0]:
                tid = active_ids[k]
                obs[tid][i] = (float(p1[k, 0]), float(p1[k, 1]))
                ids2.append(tid)
                pts2.append(p1[k])
            active_ids = ids2
            active_pts = np.array(pts2, np.float32).reshape(-1, 2)
        if len(active_pts) < max_corners * 0.8:
            new = detect(grays[i], active_pts)
            for p in new:
                obs.append({i: (float(p[0]), float(p[1]))})
                active_ids.append(len(obs) - 1)
            if len(new):
                active_pts = np.vstack([active_pts, new.astype(np.float32)])
    # pistes trop courtes : inutiles
    obs = [o for o in obs if len(o) >= 3]
    return obs

# ----------------------------------------------------------------------------
# Géométrie
# ----------------------------------------------------------------------------

def rotate(points, rot_vecs):
    theta = np.linalg.norm(rot_vecs, axis=1)[:, None]
    with np.errstate(invalid='ignore', divide='ignore'):
        v = np.where(theta > 1e-12, rot_vecs / theta, 0.0)
    dot = np.sum(points * v, axis=1)[:, None]
    c, s = np.cos(theta), np.sin(theta)
    return c * points + s * np.cross(v, points) + dot * (1 - c) * v


def project(points, cam_params, f, cx, cy):
    p = rotate(points, cam_params[:, :3]) + cam_params[:, 3:6]
    z = p[:, 2:3]
    return np.hstack([f * p[:, 0:1] / z + cx, f * p[:, 1:2] / z + cy]), z.ravel()


def K_of(f, cx, cy):
    return np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])


def triangulate(K, P1, P2, x1, x2):
    A = K @ P1
    B = K @ P2
    X = cv2.triangulatePoints(A, B, x1.T.astype(np.float64), x2.T.astype(np.float64))
    return (X[:3] / X[3]).T


def pose_matrix(rvec, t):
    R, _ = cv2.Rodrigues(rvec)
    return np.hstack([R, t.reshape(3, 1)])


def cam_center(rvec, t):
    R, _ = cv2.Rodrigues(rvec)
    return -R.T @ t.reshape(3)


def ray_angle(c1, c2, X):
    a = X - c1
    b = X - c2
    cos = np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))

# ----------------------------------------------------------------------------
# Ajustement de faisceaux
# ----------------------------------------------------------------------------

def bundle_adjust(cams, pts3d, cam_idx, pt_idx, uv, f, cx, cy, fix_cams=(0,), optimize_f=True,
                  max_nfev=60, loss_scale=1.5, loss='linear'):
    nc, npnt = len(cams), len(pts3d)
    fixed = np.zeros(nc, bool)
    for c in fix_cams:
        fixed[c] = True
    free_cams = np.where(~fixed)[0]
    cam_col = -np.ones(nc, int)
    cam_col[free_cams] = np.arange(len(free_cams))
    nfc = len(free_cams)
    off_pts = nfc * 6
    off_f = off_pts + npnt * 3

    def unpack(x):
        c = cams.copy()
        c[free_cams] = x[:off_pts].reshape(-1, 6)
        p = x[off_pts:off_f].reshape(-1, 3)
        ff = x[off_f] * f if optimize_f else f
        return c, p, ff

    def fun(x):
        c, p, ff = unpack(x)
        proj, z = project(p[pt_idx], c[cam_idx], ff, cx, cy)
        r = (proj - uv)
        r[z <= 1e-6] = 50.0
        return r.ravel()

    x0 = np.hstack([cams[free_cams].ravel(), pts3d.ravel()] + ([np.array([1.0])] if optimize_f else []))
    m = len(uv) * 2
    A = lil_matrix((m, len(x0)), dtype=int)
    i = np.arange(len(uv))
    for s in range(6):
        sel = cam_col[cam_idx] >= 0
        A[2 * i[sel], cam_col[cam_idx[sel]] * 6 + s] = 1
        A[2 * i[sel] + 1, cam_col[cam_idx[sel]] * 6 + s] = 1
    for s in range(3):
        A[2 * i, off_pts + pt_idx * 3 + s] = 1
        A[2 * i + 1, off_pts + pt_idx * 3 + s] = 1
    if optimize_f:
        A[:, off_f] = 1
    res = least_squares(fun, x0, jac_sparsity=A, x_scale='jac', loss=loss, f_scale=loss_scale,
                        method='trf', max_nfev=max_nfev, verbose=0)
    c, p, ff = unpack(res.x)
    r = res.fun.reshape(-1, 2)
    err = np.linalg.norm(r, axis=1)
    return c, p, float(ff), err

# ----------------------------------------------------------------------------
# SfM incrémental
# ----------------------------------------------------------------------------

class Recon:
    def __init__(self, tracks, n_frames, f, cx, cy, log=print):
        self.tracks = tracks
        self.n = n_frames
        self.f, self.cx, self.cy = f, cx, cy
        self.cams = {}          # frame -> (rvec, t)
        self.X = {}             # track id -> 3D point
        self.log = log
        # index frame -> list de pistes
        self.by_frame = [[] for _ in range(n_frames)]
        for tid, o in enumerate(tracks):
            for fr in o:
                self.by_frame[fr].append(tid)

    @property
    def K(self):
        return K_of(self.f, self.cx, self.cy)

    def common(self, a, b):
        sa = set(self.by_frame[a])
        ids = [t for t in self.by_frame[b] if t in sa]
        x1 = np.array([self.tracks[t][a] for t in ids])
        x2 = np.array([self.tracks[t][b] for t in ids])
        return ids, x1, x2

    def init_pair(self, a, b):
        ids, x1, x2 = self.common(a, b)
        E, inl = cv2.findEssentialMat(x1, x2, self.K, cv2.RANSAC, 0.999, 1.0)
        if E is None:
            return 0
        if E.shape[0] > 3:
            E = E[:3]
        n, R, t, mask = cv2.recoverPose(E, x1, x2, self.K, mask=inl.copy())
        good = mask.ravel() > 0
        P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
        P2 = np.hstack([R, t])
        X = triangulate(self.K, P1, P2, x1[good], x2[good])
        c2 = (-R.T @ t).ravel()
        ang = ray_angle(np.zeros(3), c2, X)
        z1 = X[:, 2]
        z2 = (R @ X.T + t).T[:, 2]
        ok = (z1 > 0) & (z2 > 0) & (ang > 0.5)
        self.cams[a] = (np.zeros(3), np.zeros(3))
        self.cams[b] = (cv2.Rodrigues(R)[0].ravel(), t.ravel())
        gids = np.array(ids)[good][ok]
        for tid, p in zip(gids, X[ok]):
            self.X[int(tid)] = p
        return int(ok.sum())

    def register(self, fr, guess=None):
        ids = [t for t in self.by_frame[fr] if t in self.X]
        if len(ids) < 12:
            return False
        P = np.array([self.X[t] for t in ids])
        x = np.array([self.tracks[t][fr] for t in ids])
        if guess is not None:
            ok, rvec, tvec, inl = cv2.solvePnPRansac(P, x, self.K, None, guess[0].copy().reshape(3, 1),
                                                     guess[1].copy().reshape(3, 1), True, 300, 3.0, 0.999,
                                                     flags=cv2.SOLVEPNP_ITERATIVE)
        else:
            ok, rvec, tvec, inl = cv2.solvePnPRansac(P, x, self.K, None, iterationsCount=300,
                                                     reprojectionError=3.0, confidence=0.999,
                                                     flags=cv2.SOLVEPNP_EPNP)
        if not ok or inl is None or len(inl) < 10:
            return False
        inl = inl.ravel()
        rvec, tvec = cv2.solvePnPRefineLM(P[inl], x[inl], self.K, None, rvec, tvec)
        self.cams[fr] = (rvec.ravel(), tvec.ravel())
        return len(inl)

    def register_fallback(self, fr, prev):
        """Image sans assez de points 3D connus : rotation par homographie (ou matrice
        essentielle s'il y a de la parallaxe), translation prolongée à vitesse constante."""
        ids, x1, x2 = self.common(prev, fr)
        if len(ids) < 15:
            return False
        K, Ki = self.K, np.linalg.inv(self.K)
        Hm, ih = cv2.findHomography(x1, x2, cv2.RANSAC, 2.0)
        if Hm is None:
            return False
        M = Ki @ Hm @ K
        U, S, Vt = np.linalg.svd(M)
        Rr = U @ Vt
        if np.linalg.det(Rr) < 0:
            Rr = -Rr
        # parallaxe résiduelle après compensation de la rotation
        x1h = np.hstack([x1, np.ones((len(x1), 1))])
        pr = (K @ Rr @ Ki @ x1h.T).T
        pr = pr[:, :2] / pr[:, 2:3]
        par = np.median(np.linalg.norm(pr - x2, axis=1))
        r_prev, t_prev = self.cams[prev]
        Rp, _ = cv2.Rodrigues(r_prev)
        Cp = cam_center(r_prev, t_prev)
        # vitesse précédente
        if fr > prev:
            regs = [q for q in self.cams if q < prev]
            q = max(regs) if regs else None
        else:
            regs = [q for q in self.cams if q > prev]
            q = min(regs) if regs else None
        v = (Cp - cam_center(*self.cams[q])) / (prev - q) if q is not None else np.zeros(3)
        dC = v * (fr - prev)
        if par > 3.0:
            E, ie = cv2.findEssentialMat(x1, x2, K, cv2.RANSAC, 0.999, 1.0)
            if E is not None and E.shape[0] == 3:
                _, Re, te, _ = cv2.recoverPose(E, x1, x2, K, mask=ie.copy())
                Rr = Re
                d = Rp.T @ (-Re.T @ te.ravel())
                d /= np.linalg.norm(d) + 1e-12
                sp = np.linalg.norm(dC)
                dC = d * sp if sp > 0 else d * 1e-3
        Rn = Rr @ Rp
        Cn = Cp + dC
        rv = cv2.Rodrigues(Rn)[0].ravel()
        tv = -Rn @ Cn
        self.cams[fr] = (rv, tv)
        # raffinement si quelques points 3D sont visibles
        kids = [t for t in self.by_frame[fr] if t in self.X]
        if len(kids) >= 8:
            P = np.array([self.X[t] for t in kids])
            x = np.array([self.tracks[t][fr] for t in kids])
            pr, z = project(P, np.tile(np.hstack([rv, tv]), (len(P), 1)), self.f, self.cx, self.cy)
            ok = (z > 0) & (np.linalg.norm(pr - x, axis=1) < 8)
            if ok.sum() >= 8:
                rr, tt = cv2.solvePnPRefineLM(P[ok], x[ok], K, None, rv.reshape(3, 1).copy(), tv.reshape(3, 1).copy())
                self.cams[fr] = (rr.ravel(), tt.ravel())
        self.log(f"  ~ image {fr} : secours (parallaxe {par:.1f}px)")
        return True

    def triangulate_new(self, fr, min_angle=0.6, max_err=3.0):
        if fr not in self.cams:
            return 0
        r1, t1 = self.cams[fr]
        P1 = pose_matrix(r1, t1)
        c1 = cam_center(r1, t1)
        added = 0
        reg = sorted(self.cams.keys())
        for tid in self.by_frame[fr]:
            if tid in self.X:
                continue
            o = self.tracks[tid]
            # autre image clé enregistrée la plus éloignée dans la piste
            cands = [g for g in o if g in self.cams and g != fr]
            if not cands:
                continue
            g = max(cands, key=lambda q: abs(q - fr))
            r2, t2 = self.cams[g]
            P2 = pose_matrix(r2, t2)
            X = triangulate(self.K, P1, P2, np.array([o[fr]]), np.array([o[g]]))[0]
            c2 = cam_center(r2, t2)
            if ray_angle(c1, c2, X[None])[0] < min_angle:
                continue
            ok = True
            for h in [fr, g]:
                rv, tv = self.cams[h]
                pr, z = project(X[None], np.hstack([rv, tv])[None], self.f, self.cx, self.cy)
                if z[0] <= 0 or np.linalg.norm(pr[0] - np.array(o[h])) > max_err:
                    ok = False
                    break
            if ok:
                self.X[tid] = X
                added += 1
        return added

    def ba(self, frames=None, optimize_f=True, fix=None, max_nfev=60, prune=4.0):
        frames = sorted(self.cams.keys()) if frames is None else sorted(frames)
        fidx = {fr: i for i, fr in enumerate(frames)}
        tids = sorted(self.X.keys())
        tidx = {t: i for i, t in enumerate(tids)}
        ci, pi, uv = [], [], []
        for t in tids:
            for fr, xy in self.tracks[t].items():
                if fr in fidx:
                    ci.append(fidx[fr]); pi.append(tidx[t]); uv.append(xy)
        ci, pi, uv = np.array(ci), np.array(pi), np.array(uv)
        # points vus par au moins 2 caméras du lot
        cnt = np.bincount(pi, minlength=len(tids))
        cams = np.array([np.hstack(self.cams[fr]) for fr in frames])
        pts = np.array([self.X[t] for t in tids])
        fix = [0] if fix is None else [fidx[x] for x in fix if x in fidx]
        cams, pts, f, err = bundle_adjust(cams, pts, ci, pi, uv, self.f, self.cx, self.cy,
                                          fix_cams=fix, optimize_f=optimize_f, max_nfev=max_nfev)
        self.f = f
        for fr, c in zip(frames, cams):
            self.cams[fr] = (c[:3], c[3:6])
        for t, p in zip(tids, pts):
            self.X[t] = p
        # élagage des points aberrants
        bad = np.unique(pi[err > prune])
        for b in bad:
            self.X.pop(tids[b], None)
        for b in np.where(cnt < 2)[0]:
            self.X.pop(tids[b], None)
        return float(np.median(err)), len(bad)


def median_flow(tracks, by_frame, a, b):
    sa = set(by_frame[a])
    d = [np.hypot(tracks[t][b][0] - tracks[t][a][0], tracks[t][b][1] - tracks[t][a][1])
         for t in by_frame[b] if t in sa]
    return (np.median(d) if d else 0.0), len(d)


def choose_keyframes(tracks, by_frame, n, flow_px):
    keys = [0]
    for i in range(1, n):
        mf, nc = median_flow(tracks, by_frame, keys[-1], i)
        if mf > flow_px or nc < 150:
            keys.append(i if (i - keys[-1]) == 1 or nc >= 150 else i - 1)
    if keys[-1] != n - 1:
        keys.append(n - 1)
    return sorted(set(keys))


def run_sfm(tracks, n, f0, cx, cy, log=print, flow_px=25):
    R = Recon(tracks, n, f0, cx, cy, log)
    keys = choose_keyframes(tracks, R.by_frame, n, flow_px)
    log(f"  images clés : {len(keys)} -> {keys}")
    # paire initiale : premières images clés avec parallaxe suffisante et E >> H
    best = None
    for j in range(1, min(len(keys), 8)):
        a, b = keys[0], keys[j]
        ids, x1, x2 = R.common(a, b)
        if len(ids) < 50:
            break
        E, ie = cv2.findEssentialMat(x1, x2, R.K, cv2.RANSAC, 0.999, 1.0)
        Hm, ih = cv2.findHomography(x1, x2, cv2.RANSAC, 1.5)
        ne, nh = int(ie.sum()), int(ih.sum())
        mf = np.median(np.linalg.norm(x2 - x1, axis=1))
        score = ne * (1.0 - min(1.0, nh / max(ne, 1)) + 0.05) * min(1.0, mf / 40)
        log(f"  paire 0-{b}: E={ne} H={nh} flux={mf:.1f}px score={score:.1f}")
        if best is None or score > best[0]:
            best = (score, a, b)
    _, a, b = best
    npts = R.init_pair(a, b)
    log(f"  initialisation sur {a}-{b} : {npts} points")
    R.ba(optimize_f=False)
    # ajout des images clés dans l'ordre (vers l'avant puis vers l'arrière)
    order = [k for k in keys if k > b] + [k for k in reversed(keys) if a < k < b] + [k for k in reversed(keys) if k < a]
    since_ba = 0
    for k in order:
        prev = min(R.cams.keys(), key=lambda q: abs(q - k))
        saved = dict(R.cams)
        ok = R.register(k, guess=R.cams[prev])
        if not ok:
            ok = R.register(k)
        if not ok or ok < 25:
            if ok:
                R.cams = saved
            if R.register_fallback(k, prev):
                ok = -1
        if not ok:
            log(f"  ! image clé {k} non enregistrée")
            continue
        added = R.triangulate_new(k)
        since_ba += 1
        if since_ba >= 4:
            local = sorted(R.cams.keys(), key=lambda q: abs(q - k))[:10]
            med, nb = R.ba(frames=None, optimize_f=False, max_nfev=25)
            since_ba = 0
        log(f"  + clé {k}: {ok} inliers, +{added} pts, total {len(R.X)}")
    med, nb = R.ba(optimize_f=True, max_nfev=100)
    log(f"  BA global : erreur médiane {med:.2f}px, f={R.f:.1f}px, {nb} points élagués")
    for k in keys:
        R.triangulate_new(k, min_angle=1.0)
    med, nb = R.ba(optimize_f=True, max_nfev=100)
    log(f"  BA global 2 : erreur médiane {med:.2f}px, f={R.f:.1f}px, {len(R.X)} points")
    # toutes les images
    keyset = set(R.cams.keys())
    for i in range(n):
        if i in keyset:
            continue
        prev = min(keyset, key=lambda q: abs(q - i))
        ok = R.register(i, guess=R.cams[prev])
        if not ok or ok < 25:
            if not R.register_fallback(i, prev) and not ok:
                log(f"  ! image {i} non recalée")
    return R, keys

# ----------------------------------------------------------------------------
# Repère monde : verticale (lignes verticales + plan du sol), dérive, échelle
# ----------------------------------------------------------------------------

def rot_between(a, b):
    """Rotation minimale qui amène la direction a sur la direction b."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    s, c = np.linalg.norm(v), float(a @ b)
    if s < 1e-10:
        return np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / s ** 2)


def angle_deg(a, b, unsigned=True):
    c = (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.degrees(np.arccos(np.clip(abs(c) if unsigned else c, -1, 1))))


def detect_segments(frames, box, step=2):
    y0, y1, x0, x1 = box
    if hasattr(cv2, 'ximgproc'):
        det = cv2.ximgproc.createFastLineDetector(length_threshold=40, distance_threshold=1.41,
                                                  canny_th1=30, canny_th2=80, do_merge=True)
    else:
        det = cv2.createLineSegmentDetector()
    segs = []
    for i in range(0, len(frames), step):
        g = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
        L = det.detect(g)
        L = L[0] if isinstance(L, tuple) else L
        if L is None:
            continue
        for xa, ya, xb, yb in L.reshape(-1, 4):
            if min(ya, yb) < y0 + 6 or max(ya, yb) > y1 - 6 or min(xa, xb) < x0 + 6 or max(xa, xb) > x1 - 6:
                continue
            segs.append((i, xa, ya, xb, yb))
    return np.array(segs, float)


class VerticalFit:
    """Direction verticale du monde = point de fuite commun des segments verticaux de toutes les images."""
    def __init__(self, segs, Rmap, K, frame_sel):
        sel = np.isin(segs[:, 0].astype(int), list(frame_sel)) & np.isin(segs[:, 0].astype(int), list(Rmap))
        s = segs[sel]
        self.fi = s[:, 0].astype(int)
        P1, P2 = s[:, 1:3], s[:, 3:5]
        self.M = (P1 + P2) / 2
        D = P2 - P1
        self.Ln = np.linalg.norm(D, axis=1)
        self.D = D / self.Ln[:, None]
        self.R = np.array([Rmap[i] for i in self.fi])
        self.K = K

    def resid(self, u):
        v = (self.K @ (self.R @ u).T).T
        d = v[:, :2] - self.M * v[:, 2:3]
        d /= np.linalg.norm(d, axis=1)[:, None] + 1e-12
        return np.abs(self.D[:, 0] * d[:, 1] - self.D[:, 1] * d[:, 0])

    def fit(self, u0, thr_deg=3.0):
        uv = lambda p: np.array([np.sin(p[0]) * np.cos(p[1]), np.sin(p[0]) * np.sin(p[1]), np.cos(p[0])])
        u = u0 / np.linalg.norm(u0)
        for it in range(6):
            inl = self.resid(u) < np.sin(np.radians(thr_deg * (2 if it == 0 else 1)))
            if inl.sum() < 10:
                return u, 0.0
            w = np.sqrt(self.Ln[inl])
            p0 = [np.arccos(np.clip(u[2], -1, 1)), np.arctan2(u[1], u[0])]
            r = least_squares(lambda p: self.resid(uv(p))[inl] * w, p0, loss='soft_l1', f_scale=0.02)
            u = uv(r.x)
        inl = self.resid(u) < np.sin(np.radians(thr_deg))
        return u, float(self.Ln[inl].sum())


def vertical_from_lines(segs, Rmap, K, frame_ids, seeds, log=print, check_level=True, n_random=40):
    vf = VerticalFit(segs, Rmap, K, frame_ids)
    if len(vf.fi) < 50:
        return None, 0.0
    first = min(frame_ids)
    R0 = Rmap[first]
    sols = []
    rng = np.random.default_rng(0)
    for u0 in list(seeds) + list(rng.normal(size=(n_random, 3))):
        u, sup = vf.fit(np.asarray(u0, float))
        if sup <= 0:
            continue
        if u @ (-R0[1]) < 0:
            u = -u
        roll = np.degrees(np.arcsin(np.clip(R0[0] @ u, -1, 1)))
        pitch = np.degrees(np.arcsin(np.clip(R0[2] @ u, -1, 1)))
        # une verticale plausible : première image à peu près de niveau, nacelle pas à la verticale
        if not check_level or (abs(roll) < 20 and abs(pitch) < 70):
            sols.append((sup, u))
    if not sols:
        return None, 0.0
    sols.sort(key=lambda s: -s[0])
    return sols[0][1], sols[0][0]


def ground_normal(cams, X, f, cx, cy, frame_ids, u_ref, box, max_dev=35, log=print):
    """Plan dominant vu dans la moitié basse des images (le sol), proche de l'horizontale."""
    y0, y1, x0, x1 = box
    vis = np.zeros(len(X), int)
    for i in frame_ids:
        rv, tv = cams[i]
        pr, z = project(X, np.tile(np.hstack([rv, tv]), (len(X), 1)), f, cx, cy)
        vis += (z > 0) & (pr[:, 0] > x0) & (pr[:, 0] < x1) & (pr[:, 1] > (y0 + y1) / 2) & (pr[:, 1] < y1)
    S = X[vis >= max(2, len(frame_ids) // 4)]
    if len(S) < 60:
        return None, None
    Cm = np.mean([cam_center(*cams[i]) for i in frame_ids], axis=0)
    d = np.linalg.norm(S - Cm, axis=1)
    S = S[d < np.percentile(d, 90)]
    thr = 0.015 * np.median(np.linalg.norm(S - np.median(S, 0), axis=1))
    rng = np.random.default_rng(3)
    best = None
    for _ in range(6000):
        s = S[rng.choice(len(S), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        nn = np.linalg.norm(n)
        if nn < 1e-12:
            continue
        n /= nn
        if angle_deg(n, u_ref) > max_dev:
            continue
        c = int((np.abs((S - s[0]) @ n) < thr).sum())
        if best is None or c > best[0]:
            best = (c, n, s[0])
    if best is None or best[0] < 60:
        return None, None
    inl = S[np.abs((S - best[2]) @ best[1]) < thr]
    n = np.linalg.svd(inl - inl.mean(0))[2][-1]
    if n @ u_ref < 0:
        n = -n
    log(f"  sol : {len(inl)} points sur {len(S)}, écart à la verticale de départ {angle_deg(n, u_ref):.1f}°")
    return n, inl


def dominant_plane(X, C, iters=3000):
    """Plus grand plan de la scène, normale tournée vers les caméras. Renvoie (normale, part des points, part des caméras du bon côté)."""
    X = X[np.isfinite(X).all(1)]
    if len(X) < 100:
        return None, 0.0, 0.0
    d = np.linalg.norm(X - np.median(C, 0), axis=1); S = X[d < np.percentile(d, 85)]
    thr = 0.012 * np.median(np.linalg.norm(S - np.median(S, 0), axis=1))
    rng = np.random.default_rng(5); best = None
    for _ in range(iters):
        s3 = S[rng.choice(len(S), 3, replace=False)]
        n = np.cross(s3[1] - s3[0], s3[2] - s3[0]); nn = np.linalg.norm(n)
        if nn < 1e-12:
            continue
        n /= nn; c = int((np.abs((S - s3[0]) @ n) < thr).sum())
        if best is None or c > best[0]:
            best = (c, n, s3[0])
    if best is None:
        return None, 0.0, 0.0
    inl = S[np.abs((S - best[2]) @ best[1]) < thr]
    n = np.linalg.svd(inl - inl.mean(0))[2][-1]; p0 = inl.mean(0)
    sd = (C - p0) @ n
    if np.median(sd) < 0:
        n, sd = -n, -sd
    return n, len(inl) / len(S), float((sd > 0).mean())


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def build_world(frames, cams, X, f, cx, cy, box, log=print, vp_frac=0.7, ground_frac=0.15):
    """Repère final (x = est, y = nord = direction initiale du regard, z = haut), avec correction
    progressive de la dérive d'orientation entre deux ancrages de la verticale :
      - début : lignes verticales (façades, poteaux) sur les premiers ~70 % du plan
      - fin   : normale du sol sur les derniers ~15 %"""
    fl = sorted(cams.keys())
    n = len(frames)
    Rmap = {i: cv2.Rodrigues(cams[i][0])[0] for i in fl}
    Rs = np.array([Rmap[i] for i in fl])
    C = np.array([cam_center(*cams[i]) for i in fl])
    K = K_of(f, cx, cy)
    right = Rs[:, 0, :]
    w, V = np.linalg.eigh(right.T @ right)
    seeds = [V[:, 0], np.cross(right[0], right[-1]) + 1e-9, -Rs[0][1]]
    segs = detect_segments(frames, box)
    a_end = int(n * vp_frac)
    u_start, sup = vertical_from_lines(segs, Rmap, K, [i for i in fl if i < a_end], seeds, log)
    info = {}
    if u_start is None:
        u_start = V[:, 0] if V[:, 0] @ (-Rs[0][1]) > 0 else -V[:, 0]
        info['vertical'] = 'roll'
        # vue plongeante (route, champ vu d'en haut) : le grand plan sous la caméra est le sol
        n_dom, frac, side = dominant_plane(X, C)
        if n_dom is not None and frac > 0.3 and side > 0.9:
            u_start = n_dom; info['vertical'] = 'sol'
            log(f"  verticale : plan du sol ({frac:.0%} des points, caméra au-dessus)")
        else:
            log("  verticale : hypothèse « roulis nul » (pas assez de lignes verticales)")
    else:
        # cohérence : moitié 1 / moitié 2 de la fenêtre
        h1 = vertical_from_lines(segs, Rmap, K, [i for i in fl if i < a_end // 2], [u_start], log, False, 0)[0]
        h2 = vertical_from_lines(segs, Rmap, K, [i for i in fl if a_end // 2 <= i < a_end], [u_start], log, False, 0)[0]
        if h1 is not None and h2 is not None:
            log(f"  verticale par les lignes : écart entre les deux moitiés {angle_deg(h1, h2):.1f}°")
            info['vertical_halves_deg'] = angle_deg(h1, h2)
        info['vertical'] = 'lines'
        # les lignes de route (bords, marquages) fuient vers l'horizon et peuvent passer pour des verticales :
        # si un grand plan est presque perpendiculaire, on garde l'hypothèse où la caméra regarde le moins en l'air
        n_dom, frac, side = dominant_plane(X, C)
        if n_dom is not None and frac > 0.35 and side > 0.9 and angle_deg(n_dom, u_start) > 60:
            def score(u):
                p = float(np.median(np.degrees(np.arcsin(np.clip(Rs[:, 2] @ u, -1, 1)))))
                return abs(p) + (40 if p > 20 else 0), p
            (sa, pa), (sb, pb) = score(u_start), score(n_dom)
            if sb < sa:
                log(f"  verticale : les lignes donnaient une caméra à {pa:+.0f}°, le plan du sol à {pb:+.0f}° → sol retenu")
                u_start = n_dom; info['vertical'] = 'sol'
    g_ids = [i for i in fl if i >= int(n * (1 - ground_frac))]
    u_end, ground_pts = ground_normal(cams, X, f, cx, cy, g_ids, u_start, box, log=log)
    drift = angle_deg(u_end, u_start) if u_end is not None else 0.0
    info['drift_deg'] = drift
    b_mid = int(np.mean(g_ids)) if g_ids else n - 1
    if u_end is None or drift < 2.0:
        u_end = u_start
        log("  pas de correction de dérive")
    else:
        log(f"  dérive d'orientation mesurée : {drift:.1f}°, corrigée progressivement entre les images {a_end} et {b_mid}")
    # verticale locale (dans le repère SfM) pour chaque image, et rotation corrective
    Qs = []
    for i in fl:
        s = smoothstep((i - a_end) / max(1, b_mid - a_end))
        u_i = rot_between(u_start, u_end)
        # interpolation sphérique de la verticale
        ang = np.radians(angle_deg(u_start, u_end, unsigned=False)) * s
        axis = np.cross(u_start, u_end)
        if np.linalg.norm(axis) > 1e-12:
            u_i = cv2.Rodrigues(axis / np.linalg.norm(axis) * ang)[0] @ u_start
        else:
            u_i = u_start
        Qs.append(rot_between(u_i, u_start))
    Qs = np.array(Qs)
    # positions corrigées (déplacements ré-orientés), orientations corrigées
    P = np.zeros_like(C)
    P[0] = C[0]
    for k in range(1, len(fl)):
        P[k] = P[k - 1] + Qs[k] @ (C[k] - C[k - 1])
    Rc = np.array([R @ Q.T for R, Q in zip(Rs, Qs)])
    # repère ENU local
    up = u_start / np.linalg.norm(u_start)
    f0 = Rc[0][2] - up * (Rc[0][2] @ up)
    if np.linalg.norm(f0) < 1e-6:
        f0 = -Rc[0][1] - up * (-Rc[0][1] @ up)
    yv = f0 / np.linalg.norm(f0)
    xv = np.cross(yv, up)
    W = np.vstack([xv, yv, up])
    Pw = (W @ P.T).T
    # points : rattachés à l'image médiane qui les voit
    idx_of = {fr: k for k, fr in enumerate(fl)}
    sub = fl[:: max(1, len(fl) // 40)]
    seen_sum = np.zeros(len(X))
    seen_cnt = np.zeros(len(X))
    for i in sub:
        rv, tv = cams[i]
        pr, z = project(X, np.tile(np.hstack([rv, tv]), (len(X), 1)), f, cx, cy)
        ok = (z > 0) & (pr[:, 0] > box[2]) & (pr[:, 0] < box[3]) & (pr[:, 1] > box[0]) & (pr[:, 1] < box[1])
        seen_sum[ok] += idx_of[i]
        seen_cnt[ok] += 1
    kref = np.where(seen_cnt > 0, np.round(seen_sum / np.maximum(seen_cnt, 1)), 0).astype(int)
    Xc = np.array([P[k] + Qs[k] @ (x - C[k]) for x, k in zip(X, kref)])
    Xw = (W @ Xc.T).T
    zg = None
    if ground_pts is not None:
        gi = [int(np.argmin(np.linalg.norm(X - g, axis=1))) for g in ground_pts[:: max(1, len(ground_pts) // 300)]]
        zg = float(np.median(Xw[gi, 2]))
    return dict(frames=fl, Pw=Pw, Rw=np.array([(W @ R.T).T for R in Rc]), Xw=Xw, ground_z=zg,
                info=info, kref=kref)


def ground_height(Xw, up_axis=2):
    """Repli : plan horizontal le plus peuplé parmi les points bas."""
    z = Xw[:, up_axis]
    lo, hi = np.percentile(z, [1, 60])
    hist, edges = np.histogram(z[(z >= lo) & (z <= hi)], bins=60)
    k = int(np.argmax(hist))
    return 0.5 * (edges[k] + edges[k + 1])

# ----------------------------------------------------------------------------
# Litchi
# ----------------------------------------------------------------------------

LITCHI_HEADER = ("latitude,longitude,altitude(m),heading(deg),curvesize(m),rotationdir,gimbalmode,"
                 "gimbalpitchangle," + ",".join(f"actiontype{i},actionparam{i}" for i in range(1, 16)) +
                 ",altitudemode,speed(m/s),poi_latitude,poi_longitude,poi_altitude(m),poi_altitudemode,"
                 "photo_timeinterval,photo_distinterval")


def enu_to_latlon(e, n, lat0, lon0):
    Rearth = 6378137.0
    lat = lat0 + np.degrees(n / Rearth)
    lon = lon0 + np.degrees(e / (Rearth * math.cos(math.radians(lat0))))
    return lat, lon


def resample_waypoints(P, spacing, max_wp=99):
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    L = s[-1]
    nwp = int(min(max_wp, max(2, round(L / spacing) + 1)))
    targets = np.linspace(0, L, nwp)
    idx = np.searchsorted(s, targets).clip(1, len(s) - 1)
    a = (targets - s[idx - 1]) / np.maximum(s[idx] - s[idx - 1], 1e-9)
    return idx - 1, a, targets, L


def litchi_waypoints(traj, lat0, lon0, spacing=4.0, min_alt=3.0, max_speed=15.0, time_scale=1.0):
    P = np.array(traj['pos'])
    t = np.array(traj['t'])
    yaw = np.array(traj['heading'])
    pitch = np.array(traj['pitch'])
    i0, a, s, L = resample_waypoints(P, spacing)
    lerp = lambda arr, k, w: arr[k] * (1 - w) + arr[k + 1] * w
    def lerp_angle(arr, k, w):
        d = ((arr[k + 1] - arr[k] + 180) % 360) - 180
        return (arr[k] + w * d) % 360
    wp_t = np.array([lerp(t, k, w) for k, w in zip(i0, a)])
    wps = []
    for j, (k, w) in enumerate(zip(i0, a)):
        e, nn, z = lerp(P, k, w)
        lat, lon = enu_to_latlon(e, nn, lat0, lon0)
        if j < len(s) - 1:
            v = (s[j + 1] - s[j]) / max(1e-3, (wp_t[j + 1] - wp_t[j]) * time_scale)
        else:
            v = wps[-1]['speed'] if wps else 2.0
        wps.append(dict(lat=lat, lon=lon, alt=max(min_alt, float(z)), heading=float(lerp_angle(yaw, k, w)),
                        pitch=float(np.clip(lerp(pitch, k, w), -90, 30)), speed=float(np.clip(v, 0.5, max_speed)),
                        curve=0.2 if j in (0, len(s) - 1) else round(min(spacing * 0.45, 8.0), 1)))
    return wps, L


def litchi_csv(wps):
    actions = ",".join(["-1,0"] * 15)
    rows = [f"{w['lat']:.8f},{w['lon']:.8f},{w['alt']:.2f},{w['heading']:.1f},{w['curve']},0,2,{w['pitch']:.1f},"
            f"{actions},0,{w['speed']:.2f},0,0,0,0,-1,-1" for w in wps]
    return LITCHI_HEADER + "\n" + "\n".join(rows) + "\n"


def litchi_kml(wps, name="Trajectoire video"):
    coords = " ".join(f"{w['lon']:.8f},{w['lat']:.8f},{w['alt']:.2f}" for w in wps)
    return ("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<kml xmlns=\"http://www.opengis.net/kml/2.2\"><Document>"
            f"<name>{name}</name><Placemark><name>{name}</name><LineString><altitudeMode>relativeToGround</altitudeMode>"
            f"<coordinates>{coords}</coordinates></LineString></Placemark></Document></kml>\n")

# ----------------------------------------------------------------------------
# Programme principal
# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('input')
    ap.add_argument('--start', type=float, default=0.0)
    ap.add_argument('--end', type=float, default=None)
    ap.add_argument('--fps', type=float, default=12.0, help="images/s analysées (ou cadence du .mjpeg)")
    ap.add_argument('--out', default='sortie')
    ap.add_argument('--max-width', type=int, default=1280)
    ap.add_argument('--hfov', type=float, default=60.0, help="champ horizontal initial (deg), affiné ensuite")
    ap.add_argument('--reuse', action='store_true', help="réutiliser recon.npz déjà calculé dans --out")
    ap.add_argument('--end-alt', type=float, default=None, help="hauteur de la caméra au-dessus du sol à la fin (m)")
    ap.add_argument('--start-alt', type=float, default=None, help="hauteur de la caméra au-dessus du sol au début (m)")
    ap.add_argument('--scale', type=float, default=None, help="mètres par unité de reconstruction (prioritaire)")
    ap.add_argument('--lat', type=float, default=43.6108)
    ap.add_argument('--lon', type=float, default=3.8767)
    ap.add_argument('--heading', type=float, default=0.0, help="cap de départ (deg, 0 = nord)")
    ap.add_argument('--min-alt', type=float, default=3.0)
    ap.add_argument('--waypoint-spacing', type=float, default=4.0)
    ap.add_argument('--time-scale', type=float, default=1.0, help=">1 = vol plus lent que la vidéo")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    log = lambda *a: print(*a, flush=True)

    t0 = time.time()
    if args.input.lower().endswith(('.mjpeg', '.mjpg')):
        frames = read_mjpeg(args.input)
        fps = args.fps
    else:
        frames, fps = read_video(args.input, args.start, args.end, args.fps)
    frames = resize_max(frames, args.max_width)
    n = len(frames)
    log(f"{n} images à {fps:.2f} img/s ({n / fps:.1f} s), {frames[0].shape[1]}x{frames[0].shape[0]}")
    y0, y1, x0, x1 = detect_letterbox(frames)
    box = (y0, y1, x0, x1)
    H, W = frames[0].shape[:2]
    log(f"zone utile : x {x0}-{x1}, y {y0}-{y1}")
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    rec_path = os.path.join(args.out, 'recon.npz')

    if args.reuse and os.path.exists(rec_path):
        d = np.load(rec_path)
        cams = {int(i): (r, t) for i, r, t in zip(d['frames'], d['rvecs'], d['tvecs'])}
        X, f = d['X'], float(d['f'])
        keys = []
        log(f"reconstruction réutilisée : {len(cams)} images, {len(X)} points, f={f:.0f}px")
    else:
        mask = np.zeros((H, W), np.uint8)
        mask[y0 + 8:y1 - 8, x0 + 8:x1 - 8] = 255
        clahe = cv2.createCLAHE(2.0, (8, 8))
        grays = [clahe.apply(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)) for fr in frames]
        log("suivi de points…")
        tracks = track_points(grays, mask)
        log(f"  {len(tracks)} pistes, longueur médiane {np.median([len(o) for o in tracks]):.0f} images")
        f0 = ((x1 - x0) / 2.0) / math.tan(math.radians(args.hfov / 2))
        log("reconstruction…")
        R, keys = run_sfm(tracks, n, f0, cx, cy, log)
        cams, X, f = R.cams, np.array(list(R.X.values())), R.f
        fl = sorted(cams.keys())
        np.savez(rec_path, frames=np.array(fl), rvecs=np.array([cams[i][0] for i in fl]),
                 tvecs=np.array([cams[i][1] for i in fl]), X=X, f=f, cx=cx, cy=cy, box=np.array(box))
    hfov = 2 * math.degrees(math.atan((x1 - x0) / 2.0 / f))
    log(f"  champ horizontal estimé : {hfov:.1f}°")

    log("repère monde…")
    Wd = build_world(frames, cams, X, f, cx, cy, box, log)
    Pw, Rw, Xw = Wd['Pw'], Wd['Rw'], Wd['Xw']
    fl = Wd['frames']
    zg = Wd['ground_z'] if Wd['ground_z'] is not None else ground_height(Xw)
    h_start, h_end = Pw[0, 2] - zg, Pw[-1, 2] - zg
    if args.scale:
        s = args.scale
    elif args.end_alt:
        s = args.end_alt / max(h_end, 1e-6)
    elif args.start_alt:
        s = args.start_alt / max(h_start, 1e-6)
    else:
        s = 1.0
    log(f"  hauteurs au-dessus du sol (unités) : départ {h_start:.2f}, fin {h_end:.2f} ; échelle {s:.3f} m/unité")

    # couleurs des points
    cols = []
    for x, k in zip(X, Wd['kref']):
        i = fl[k]
        rv, tv = cams[i]
        pr, z = project(x[None], np.hstack([rv, tv])[None], f, cx, cy)
        u, v = int(np.clip(pr[0, 0], 0, W - 1)), int(np.clip(pr[0, 1], 0, H - 1))
        b, g, r = frames[i][v, u]
        cols.append((int(r), int(g), int(b)))
    cols = np.array(cols)

    tt = np.array(fl) / fps
    origin = np.array([Pw[0, 0], Pw[0, 1], zg])
    P = (Pw - origin) * s
    fwd, rgt = Rw[:, 2, :], Rw[:, 0, :]
    yaw = np.degrees(np.unwrap(np.arctan2(fwd[:, 0], fwd[:, 1])))
    pitch = np.degrees(np.arcsin(np.clip(fwd[:, 2], -1, 1)))
    roll = np.degrees(np.arcsin(np.clip(rgt[:, 2], -1, 1)))
    if len(P) >= 11:
        P = savgol_filter(P, 9, 2, axis=0)
        yaw = savgol_filter(yaw, 9, 2)
        pitch = savgol_filter(pitch, 9, 2)
        roll = savgol_filter(roll, 9, 2)
    th = math.radians(args.heading)
    Rz = np.array([[math.cos(th), math.sin(th), 0], [-math.sin(th), math.cos(th), 0], [0, 0, 1]])
    P = (Rz @ P.T).T
    Xd = (Rz @ ((Xw - origin) * s).T).T
    yaw = (yaw + args.heading) % 360
    d = np.linalg.norm(Xd - P.mean(0), axis=1)
    keep = d < np.percentile(d, 95)

    traj = dict(t=(tt - tt[0]).round(4).tolist(), pos=P.round(3).tolist(), heading=yaw.round(2).tolist(),
                pitch=pitch.round(2).tolist(), roll=roll.round(2).tolist(), frames=[int(x) for x in fl], fps=fps,
                hfov=hfov, aspect=(x1 - x0) / (y1 - y0), scale_m_per_unit=s, start_height_units=float(h_start),
                end_height_units=float(h_end), info=Wd['info'])
    json.dump(traj, open(os.path.join(args.out, 'trajectoire.json'), 'w'))
    json.dump(dict(xyz=Xd[keep].round(3).tolist(), rgb=cols[keep].tolist()), open(os.path.join(args.out, 'nuage.json'), 'w'))
    wps, L = litchi_waypoints(traj, args.lat, args.lon, args.waypoint_spacing, args.min_alt, time_scale=args.time_scale)
    open(os.path.join(args.out, 'litchi_mission.csv'), 'w').write(litchi_csv(wps))
    open(os.path.join(args.out, 'trajectoire.kml'), 'w').write(litchi_kml(wps))
    dur = tt[-1] - tt[0]
    log(f"trajet : {L:.1f} m en {dur:.1f} s, {len(wps)} waypoints, altitude {P[:, 2].min():.1f}–{P[:, 2].max():.1f} m, "
        f"roulis {roll.min():.0f}…{roll.max():.0f}°, tangage {pitch.min():.0f}…{pitch.max():.0f}°")
    log(f"terminé en {time.time() - t0:.0f} s -> {args.out}")


if __name__ == '__main__':
    main()
