#!/usr/bin/env python3
"""
video2drone.py — plan-séquence → trajectoire caméra 3D + sujet filmé + volumes → mission Litchi.

Une seule commande, des étapes mises en cache (relancer = quelques secondes), un résumé court.

  python video2drone.py extrait.mjpeg --name "1917 — The Front Line (3:44–4:47)" --out sortie/
  python video2drone.py film.mp4 --start 224 --end 287 --name "..." --out sortie/

Deux modes, choisis automatiquement :
  - suivi du sujet (une personne présente sur ≥ 50 % du plan) : distance par la taille du personnage,
    hauteur et tangage par l'horizon, déplacement par le défilement du sol (subject_mode.py) ;
  - reconstruction 3D (décor, bâtiments) : SfM rapide à fenêtre glissante + volumes automatiques.
Sorties dans --out : viewer/data/ (à publier avec la visionneuse, qui exporte le CSV Litchi),
controle.jpg (planche de contrôle à regarder une fois), resume.json, cache.pkl (relance en secondes).
Dépend de drone_path.py (même dossier), detect.py et yolox.onnx (opencv_zoo, object_detection_yolox_2022nov).
"""
import argparse, json, math, os, pickle, sys, time
import numpy as np, cv2
from scipy.signal import savgol_filter, medfilt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drone_path import (read_mjpeg, read_video, resize_max, detect_letterbox, track_points, Recon, bundle_adjust,
                        choose_keyframes, project, cam_center, build_world, ground_height, K_of, litchi_csv,
                        enu_to_latlon, angle_deg)

LOG = []
def COCO_KEEP_GET(c):
    from detect import COCO_KEEP
    return COCO_KEEP.get(c, 'objet')
def log(*a):
    s = " ".join(str(x) for x in a); LOG.append(s); print(s, flush=True)

# ---------------------------------------------------------------- images
def ffmpeg_exe():
    import shutil
    exe = shutil.which('ffmpeg')
    if exe is None:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    return exe


def export_clip(args, vd):
    """Copie de l'extrait en MP4 léger (H.264, sans son) pour la comparaison synchronisée dans la visionneuse."""
    import subprocess
    os.makedirs(vd, exist_ok=True)
    dst = os.path.join(vd, 'extrait.mp4')
    for f in ('extrait.mp4', 'extrait.webm'):
        if os.path.exists(os.path.join(vd, f)):
            return f
    enc = ['-vf', f'scale={args.max_width}:-2', '-an', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '27',
           '-pix_fmt', 'yuv420p', '-movflags', '+faststart', dst]
    if args.input.lower().endswith(('.mjpeg', '.mjpg')):
        cmd = [ffmpeg_exe(), '-v', 'error', '-y', '-f', 'mjpeg', '-framerate', str(args.fps), '-i', args.input] + enc
    else:
        ss = ['-ss', str(args.clip_start)] if args.clip_start else []
        to = ['-t', str(args.clip_end - args.clip_start)] if args.clip_end else []
        cmd = [ffmpeg_exe(), '-v', 'error', '-y', *ss, '-i', args.input, *to] + enc
    try:
        subprocess.run(cmd, check=True)
        return 'extrait.mp4'
    except Exception:
        try:   # ffmpeg sans H.264 : WebM (VP8), lu aussi par Chrome et Edge
            alt = os.path.join(vd, 'extrait.webm')
            cmd = cmd[:cmd.index('-c:v')] + ['-c:v', 'libvpx', '-b:v', '1500k', alt]
            subprocess.run(cmd, check=True)
            return 'extrait.webm'
        except Exception as e:
            log(f"vidéo de comparaison non créée ({e})")
            return None
def load_frames(args):
    from lecture_video import verifier_extrait  # correctif
    verifier_extrait(args)  # correctif durée réelle de la vidéo, bornes de l'extrait
    times = None
    if args.input.lower().endswith(('.mjpeg', '.mjpg')):
        raw = open(args.input, 'rb').read()
        k = raw.rfind(b'\n#CAPTURE')
        if k > 0:
            meta = json.loads(raw[k + 9:].decode()); times = np.array(meta['times'], float)
        frames = read_mjpeg(args.input)
        if times is None or len(times) != len(frames):
            times = args.start + np.arange(len(frames)) / args.fps
    else:
        # vidéo : extraction rapide par ffmpeg (fps fixe, largeur réduite), mise en cache
        mj = os.path.join(args.out, 'images.mjpeg')
        if not os.path.exists(mj):
            import subprocess
            ss = ['-ss', str(args.clip_start)] if args.clip_start else []
            to = ['-t', str(args.clip_end - args.clip_start)] if args.clip_end else []
            subprocess.run([ffmpeg_exe(), '-v', 'error', '-y', *ss, '-i', args.input, *to, '-vf',
                            f'fps={args.fps},scale={args.max_width}:-2', '-q:v', '3', '-f', 'mjpeg', mj], check=True)
        frames = read_mjpeg(mj)
        times = args.start + np.arange(len(frames)) / args.fps
    if not frames:  # correctif lecture lente et tolérante, ou message clair
        from lecture_video import reessayer
        frames, times = reessayer(args)
    frames = resize_max(frames, args.max_width)
    # doublons (capture en lecture) : on garde une image par créneau de 1/fps
    keep = [0]
    for i in range(1, len(frames)):
        if times[i] - times[keep[-1]] >= 0.6 / args.fps:
            keep.append(i)
    frames = [frames[i] for i in keep]; times = times[keep]
    # images figées (lecteur en arrière-plan) : écart nul avec la précédente
    g = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (160, 90)).astype(np.float32) for f in frames]
    d = np.array([0] + [np.abs(g[i] - g[i - 1]).mean() for i in range(1, len(g))])
    keep = [i for i in range(len(frames)) if i == 0 or d[i] > 0.15]
    frames = [frames[i] for i in keep]; times = times[keep]
    return frames, times


def find_cuts(frames, thr=0.35):
    h = []
    for f in frames:
        x = cv2.calcHist([cv2.cvtColor(f, cv2.COLOR_BGR2HSV)], [0, 1], None, [24, 16], [0, 180, 0, 256])
        h.append(cv2.normalize(x, x))
    d = np.array([1 - cv2.compareHist(h[i], h[i + 1], cv2.HISTCMP_CORREL) for i in range(len(h) - 1)])
    med = np.median(d) + 1e-6
    return [i + 1 for i in np.where((d > thr) & (d > 8 * med))[0]]

def track_static(grays, base_mask, mobile_boxes, max_corners=2500, min_dist=9, fb_max=1.2, f_thr=1.5):
    """KLT aller-retour ; nouveaux points uniquement hors des personnes/véhicules détectés."""
    lk = dict(winSize=(25, 25), maxLevel=5, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 0.01))
    n = len(grays); obs = []; ids = []; pts = np.zeros((0, 2), np.float32); H, W = base_mask.shape; cont = [0]
    def mask_for(i):
        m = base_mask.copy()
        for x, y, w, h in mobile_boxes.get(i, []):
            cv2.rectangle(m, (int(x - 8), int(y - 8)), (int(x + w + 8), int(y + h + 8)), 0, -1)
        return m
    def detect(i, existing):
        m = mask_for(i)
        for x, y in existing:
            cv2.circle(m, (int(x), int(y)), min_dist, 0, -1)
        need = max_corners - len(existing)
        if need < 50:
            return np.zeros((0, 2), np.float32)
        q = cv2.goodFeaturesToTrack(grays[i], need, 0.002, min_dist, mask=m, blockSize=7)
        return np.zeros((0, 2), np.float32) if q is None else q.reshape(-1, 2)
    for i in range(n):
        if i and len(pts):
            p1, st, _ = cv2.calcOpticalFlowPyrLK(grays[i - 1], grays[i], pts, None, **lk)
            p0r, st2, _ = cv2.calcOpticalFlowPyrLK(grays[i], grays[i - 1], p1, None, **lk)
            good = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm(pts - p0r, axis=1) < fb_max)
            xi = np.clip(p1[:, 0].astype(int), 0, W - 1); yi = np.clip(p1[:, 1].astype(int), 0, H - 1)
            good &= base_mask[yi, xi] > 0
            gi = np.where(good)[0]
            if len(gi) >= 12:
                F, inl = cv2.findFundamentalMat(pts[gi], p1[gi], cv2.FM_RANSAC, f_thr, 0.999)
                if inl is not None:
                    good = np.zeros(len(pts), bool); good[gi[inl.ravel() == 1]] = True
            keep = np.where(good)[0]
            for k in keep:
                obs[ids[k]][i] = (float(p1[k, 0]), float(p1[k, 1]))
            ids = [ids[k] for k in keep]; pts = p1[keep].reshape(-1, 2).astype(np.float32)
            cont.append(len(keep))
        elif i:
            cont.append(0)
        if len(pts) < max_corners * 0.8:
            new = detect(i, pts)
            for q in new:
                obs.append({i: (float(q[0]), float(q[1]))}); ids.append(len(obs) - 1)
            if len(new):
                pts = np.vstack([pts, new.astype(np.float32)])
    return [o for o in obs if len(o) >= 3], np.array(cont)


def segments_from_continuity(cont, min_tracks=40, min_len=24):
    """Morceaux où le suivi ne casse pas (coupe, fumée, flash) ; renvoie le plus long."""
    breaks = [i for i in range(1, len(cont)) if cont[i] < min_tracks]
    segs, s0 = [], 0
    for b in breaks + [len(cont)]:
        if b - s0 >= min_len:
            segs.append((s0, b - 1))
        s0 = b
    return segs

# ---------------------------------------------------------------- SfM rapide
def local_ba(R, window, fixed, max_pts=2500, nfev=12):
    allf = sorted(set(window) | set(fixed)); fidx = {f: i for i, f in enumerate(allf)}
    cand = {}
    for f in window:
        for t in R.by_frame[f]:
            if t in R.X:
                cand[t] = cand.get(t, 0) + 1
    tids = [t for t, c in cand.items() if c >= 2]
    if len(tids) > max_pts:
        tids = list(np.random.default_rng(0).choice(tids, max_pts, replace=False))
    if len(tids) < 20:
        return
    tidx = {t: i for i, t in enumerate(tids)}
    ci, pi, uv = [], [], []
    for t in tids:
        for f, xy in R.tracks[t].items():
            if f in fidx:
                ci.append(fidx[f]); pi.append(tidx[t]); uv.append(xy)
    cams = np.array([np.hstack(R.cams[f]) for f in allf]); pts = np.array([R.X[t] for t in tids])
    fix = [fidx[f] for f in fixed] or [0]
    cams, pts, _, err = bundle_adjust(cams, pts, np.array(ci), np.array(pi), np.array(uv), R.f, R.cx, R.cy,
                                      fix_cams=fix, optimize_f=False, max_nfev=nfev)
    for f, c in zip(allf, cams):
        R.cams[f] = (c[:3], c[3:6])
    for t, p in zip(tids, pts):
        R.X[t] = p
    for b in np.unique(np.array(pi)[err > 4]):
        R.X.pop(tids[b], None)


def retriangulate(R, frames, min_obs=2, max_err=3.0):
    K = R.K; Ki = np.linalg.inv(K)
    Rm = {f: cv2.Rodrigues(R.cams[f][0])[0] for f in frames}; C = {f: cam_center(*R.cams[f]) for f in frames}
    fs = set(frames); out = {}
    for t, o in enumerate(R.tracks):
        obs = [(f, xy) for f, xy in o.items() if f in fs]
        if len(obs) < min_obs:
            continue
        A = np.zeros((3, 3)); b = np.zeros(3)
        for f, xy in obs:
            d = Rm[f].T @ (Ki @ np.array([xy[0], xy[1], 1.0])); d /= np.linalg.norm(d)
            P = np.eye(3) - np.outer(d, d); A += P; b += P @ C[f]
        try:
            X = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            continue
        # angle de parallaxe minimal + erreur de reprojection
        f0, f1 = obs[0][0], obs[-1][0]
        a, c2 = X - C[f0], X - C[f1]
        ang = np.degrees(np.arccos(np.clip(a @ c2 / (np.linalg.norm(a) * np.linalg.norm(c2) + 1e-12), -1, 1)))
        if ang < 0.5:
            continue
        ok = True
        for f, xy in obs:
            pc = Rm[f] @ (X - C[f])
            if pc[2] <= 0 or np.hypot(K[0, 0] * pc[0] / pc[2] + K[0, 2] - xy[0], K[1, 1] * pc[1] / pc[2] + K[1, 2] - xy[1]) > max_err:
                ok = False; break
        if ok:
            out[t] = X
    R.X = out


def run_sfm_fast(tracks, n, f0, cx, cy, flow_px=30):
    R = Recon(tracks, n, f0, cx, cy, log=lambda *a: None)
    keys = choose_keyframes(tracks, R.by_frame, n, flow_px)
    best = None
    for j in range(1, min(len(keys), 8)):
        a, b = keys[0], keys[j]
        ids, x1, x2 = R.common(a, b)
        if len(ids) < 50:
            break
        E, ie = cv2.findEssentialMat(x1, x2, R.K, cv2.RANSAC, 0.999, 1.0)
        Hm, ih = cv2.findHomography(x1, x2, cv2.RANSAC, 1.5)
        ne, nh = int(ie.sum()), int(ih.sum()); mf = np.median(np.linalg.norm(x2 - x1, axis=1))
        sc = ne * (1.0 - min(1.0, nh / max(ne, 1)) + 0.05) * min(1.0, mf / 40)
        if best is None or sc > best[0]:
            best = (sc, a, b)
    _, a, b = best
    R.init_pair(a, b); R.ba(optimize_f=False, max_nfev=20)
    order = [k for k in keys if k > b] + [k for k in reversed(keys) if a < k < b]
    done = [a, b]; nfb = 0
    for c, k in enumerate(order):
        prev = min(R.cams.keys(), key=lambda q: abs(q - k))
        saved = dict(R.cams)
        ok = R.register(k, guess=R.cams[prev]) or R.register(k)
        if not ok or ok < 25:
            if ok:
                R.cams = saved
            if R.register_fallback(k, prev):
                ok = -1; nfb += 1
        if not ok:
            continue
        R.triangulate_new(k)
        done.append(k)
        if c % 5 == 4:
            win = sorted(done, key=lambda q: abs(q - k))[:10]
            fixed = sorted(set(sorted(done, key=lambda q: abs(q - k))[10:15]))
            local_ba(R, win, fixed)
    # BA global : images clés, points les mieux observés, focale libre
    kf = sorted(R.cams.keys())
    retriangulate(R, kf)
    cnt = {t: sum(1 for f in R.tracks[t] if f in R.cams) for t in R.X}
    top = sorted(cnt, key=lambda t: -cnt[t])[:5000]
    sub = {t: R.X[t] for t in top}; full = R.X; R.X = sub
    med, _ = R.ba(optimize_f=True, max_nfev=40)
    R.X = full
    retriangulate(R, kf)
    for i in range(n):
        if i in R.cams:
            continue
        prev = min(kf, key=lambda q: abs(q - i))
        ok = R.register(i, guess=R.cams[prev])
        if not ok or ok < 25:
            R.register_fallback(i, prev)
    return R, keys, med, nfb

# ---------------------------------------------------------------- sujet
def link_tracks(dets_per_frame, max_gap=6):
    """Relie les détections d'une image à l'autre (recouvrement + proximité)."""
    tracks = []
    for f, dets in dets_per_frame:
        used = set()
        for tr in sorted(tracks, key=lambda t: -len(t['f'])):
            if f - tr['f'][-1] > max_gap or tr.get('closed'):
                continue
            lx, ly, lw, lh = tr['b'][-1]; best = None
            for j, (c, s, x, y, w, h) in enumerate(dets):
                if j in used or c != tr['c']:
                    continue
                ix = max(0, min(lx + lw, x + w) - max(lx, x)); iy = max(0, min(ly + lh, y + h) - max(ly, y))
                iou = ix * iy / (lw * lh + w * h - ix * iy + 1e-9)
                dc = math.hypot(x + w / 2 - lx - lw / 2, y + h / 2 - ly - lh / 2) / max(lw, lh, w, h)
                sc = iou - 0.3 * dc
                if (iou > 0.15 or dc < 0.6) and (best is None or sc > best[0]):
                    best = (sc, j)
            if best:
                j = best[1]; used.add(j); c, s, x, y, w, h = dets[j]
                tr['f'].append(f); tr['b'].append((x, y, w, h)); tr['s'].append(s)
        for j, (c, s, x, y, w, h) in enumerate(dets):
            if j not in used:
                tracks.append(dict(c=c, f=[f], b=[(x, y, w, h)], s=[s]))
    return tracks


def merge_fragments(tracks, W, max_gap=48):
    """Recolle les morceaux d'un même objet coupés par la fumée ou une occlusion (même classe, position et taille proches)."""
    tracks = sorted(tracks, key=lambda t: t['f'][0]); out = []
    for t in tracks:
        best = None
        for o in out:
            if o['c'] != t['c'] or o['f'][-1] >= t['f'][0] or t['f'][0] - o['f'][-1] > max_gap:
                continue
            (ax, ay, aw, ah), (bx, by, bw, bh) = o['b'][-1], t['b'][0]
            dc = math.hypot(ax + aw / 2 - bx - bw / 2, ay + ah / 2 - by - bh / 2)
            if dc < 0.3 * W and 0.5 < (bh + 1) / (ah + 1) < 2:
                if best is None or dc < best[0]:
                    best = (dc, o)
        if best:
            o = best[1]; o['f'] += t['f']; o['b'] += t['b']; o['s'] += t['s']
        else:
            out.append(dict(c=t['c'], f=list(t['f']), b=list(t['b']), s=list(t['s'])))
    return out


def box_hist(frame, b):
    """Signature de couleur (teinte × saturation) d'une boîte : sert à reconnaître l'acteur quand il revient."""
    x, y, w, h = [int(round(v)) for v in b]
    crop = frame[max(0, y + h // 6):max(0, y + h - h // 6), max(0, x + w // 6):max(0, x + w - w // 6)]
    if crop.size < 30:
        return None
    hist = cv2.calcHist([cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)], [0, 1], None, [16, 8], [0, 180, 0, 256])
    return cv2.normalize(hist, hist, 1, 0, cv2.NORM_L1)


def hist_sim(a, b):
    return 0.0 if a is None or b is None else 1 - cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA)


def follow_subject(dets, box, frames=None, cls=0, seed=None):
    """Suit le sujet d'image en image.
    seed = (image, (u, v)) : point cliqué sur l'acteur ; sinon on part de la détection la plus en évidence.
    Si le sujet sort du cadre, on ne le reprend que si sa couleur ressemble à celle du départ."""
    y0, y1, x0, x1 = box; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; A = (x1 - x0) * (y1 - y0)
    def prom(d):
        c, sc, x, y, w, h = d
        cen = 1 - min(1, math.hypot(x + w / 2 - cx, y + h / 2 - cy) / (0.5 * math.hypot(x1 - x0, y1 - y0)))
        return sc * (w * h / A) ** 0.5 * (0.3 + cen)
    if seed is not None:
        fs, (us, vs) = seed
        best = None
        for f, ds in dets:
            if abs(f - fs) > 9:
                continue
            for d in ds:
                x, y, w, h = d[2:]
                inside = x - 0.1 * w <= us <= x + 1.1 * w and y - 0.05 * h <= vs <= y + 1.05 * h
                dc = math.hypot(x + w / 2 - us, y + h / 2 - vs) / max(w, h, 1)
                cost = abs(f - fs) / 9 + dc + (0 if inside else 2) + (0 if d[0] == 0 else 0.3)
                if (inside or dc < 0.8) and (best is None or cost < best[0]):
                    best = (cost, f, d)
        if best is None:
            return None
        _, f_seed, seed_d = best; cls = seed_d[0]
    D = [(f, [d for d in ds if d[0] == cls]) for f, ds in dets]
    if seed is None:
        if not any(ds for _, ds in D):
            return None
        k0 = max(range(len(D)), key=lambda k: max([prom(d) for d in D[k][1]] or [0]))
        seed_d = max(D[k0][1], key=prom)
    else:
        k0 = [k for k, (f, _) in enumerate(D) if f == f_seed][0]
    ref = box_hist(frames[D[k0][0]], seed_d[2:]) if frames is not None else None
    out = {D[k0][0]: tuple(seed_d[2:])}; sc = {D[k0][0]: seed_d[1]}; proms = [prom(seed_d)]
    for rng in (range(k0 + 1, len(D)), range(k0 - 1, -1, -1)):
        last, lastf = tuple(seed_d[2:]), D[k0][0]
        for k in rng:
            f, ds = D[k]
            if not ds:
                continue
            lx, ly, lw, lh = last; gap = abs(f - lastf)
            tol = 0.6 + 0.02 * gap
            best = None
            if gap <= 12:
                for d in ds:
                    x, y, w, h = d[2:]
                    dc = math.hypot(x + w / 2 - lx - lw / 2, y + h / 2 - ly - lh / 2) / max(lh, lw, 1)
                    ds_ = abs(math.log((h + 1) / (lh + 1)))
                    cost = dc + ds_
                    if dc < tol and ds_ < 0.7 and (best is None or cost < best[0]):
                        best = (cost, d)
            else:
                # le sujet était sorti du cadre (ou caché) : on ne reprend que quelqu'un qui lui ressemble
                cands = []
                for d in ds:
                    sim = hist_sim(ref, box_hist(frames[f], d[2:])) if ref is not None else 0.6
                    if sim >= 0.55 and prom(d) >= 0.35 * float(np.median(proms)):
                        cands.append((-(sim + 0.5 * prom(d) / max(proms)), d))
                if cands:
                    best = min(cands, key=lambda q: q[0])
            if best:
                last, lastf = tuple(best[1][2:]), f; out[f] = last; sc[f] = best[1][1]; proms.append(prom(best[1]))
    fs_ = sorted(out)
    return dict(c=cls, f=fs_, b=[out[f] for f in fs_], s=[sc[f] for f in fs_])


def pick_subject(tracks, n, W, H, box):
    """Le sujet mis en valeur : présent longtemps, grand, proche du centre de l'image."""
    y0, y1, x0, x1 = box; cxi, cyi = (x0 + x1) / 2, (y0 + y1) / 2; diag = math.hypot(x1 - x0, y1 - y0)
    best = None
    for tr in tracks:
        sc = 0.0
        for (x, y, w, h), s in zip(tr['b'], tr['s']):
            cen = 1 - min(1, math.hypot(x + w / 2 - cxi, y + h / 2 - cyi) / (0.5 * diag))
            sc += s * (w * h) / ((x1 - x0) * (y1 - y0)) ** 0.5 * (0.3 + cen)
        tr['score'] = sc
        if best is None or sc > best['score']:
            best = tr
    return best


def interp_track(tr, frames_all, max_gap=12, pad=2):
    """Boîtes image par image, interpolées seulement entre deux détections proches (≤ 1 s) :
    quand l'acteur sort du cadre, il n'y a pas de boîte inventée."""
    f = np.array(tr['f']); b = np.array(tr['b'], float)
    out = {}
    cuts = np.where(np.diff(f) > max_gap)[0]
    for seg in np.split(np.arange(len(f)), cuts + 1):
        fs, bs = f[seg], b[seg]
        fr = np.arange(max(0, fs[0] - pad), min(frames_all - 1, fs[-1] + pad) + 1)
        bb = np.stack([np.interp(fr, fs, bs[:, k]) for k in range(4)], 1)
        if len(fr) >= 7:
            bb = savgol_filter(bb, 7, 2, axis=0)
        out.update({int(a): tuple(map(float, v)) for a, v in zip(fr, bb)})
    fr = np.array(sorted(out)); return fr, np.array([out[a] for a in fr])


VEHICULES = {2: 'voiture', 3: 'moto', 5: 'bus', 7: 'camion'}
GABARITS = {'voiture': (4.5, 1.8, 1.5), 'moto': (2.0, 0.8, 1.3), 'bus': (12.0, 2.5, 3.2), 'camion': (8.0, 2.5, 3.2)}


def vehicle_tracks(dets, W, min_det=3):
    """Voitures, motos, bus, camions : une piste par véhicule (détections une image sur trois)."""
    trs = merge_fragments(link_tracks([(f, [d for d in ds if d[0] in VEHICULES]) for f, ds in dets], max_gap=9), W, max_gap=18)
    return [t for t in trs if len(t['f']) >= min_det and float(np.median(t['s'])) >= 0.45]


def vehicle_mobiles(placed, times, max_n=12):
    """Pistes au sol → boîtes pour la visionneuse. Véhicule immobile : une boîte fixe orientée sur la route."""
    out = []
    for o in placed:
        fr = np.array([a for a, _ in o['pts']]); P = np.array([p for _, p in o['pts']], float)
        if len(P) >= 5:
            P = np.c_[savgol_filter(P[:, 0], min(7, len(P) // 2 * 2 - 1), 1), savgol_filter(P[:, 1], min(7, len(P) // 2 * 2 - 1), 1)]
        kind = VEHICULES.get(o['c'], 'voiture'); L, Wd, Hh = GABARITS[kind]
        path = float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1))) if len(P) > 1 else 0.0
        span = float(np.linalg.norm(P[-1] - P[0])) if len(P) > 1 else 0.0
        moving = span > 3.0 and span > 0.4 * path
        if moving:
            v = np.gradient(P, times[fr], axis=0); hd = np.degrees(np.arctan2(v[:, 0], v[:, 1])) % 360
            track = [dict(frame=int(a), e=round(float(p[0]), 2), n=round(float(p[1]), 2), heading=round(float(h), 1)) for a, p, h in zip(fr, P, hd)]
        else:
            m = np.median(P, axis=0)
            track = [dict(frame=int(fr[0]), e=round(float(m[0]), 2), n=round(float(m[1]), 2), heading=0.0),
                     dict(frame=int(fr[-1]), e=round(float(m[0]), 2), n=round(float(m[1]), 2), heading=0.0)]
        out.append(dict(name=kind.capitalize() + (' (roule)' if moving else ' (garée)'), kind=kind, moving=bool(moving), color='#e8873a' if moving else '#9aa3ad',
                        length=L, width=Wd, height=Hh, fixed=not moving, track=track, ndet=len(P)))
    out.sort(key=lambda m: -m['ndet'])
    return out[:max_n]


def iou(a, b):
    ax, ay, aw, ah = a; bx, by, bw, bh = b
    iw = max(0, min(ax + aw, bx + bw) - max(ax, bx)); ih = max(0, min(ay + ah, by + bh) - max(ay, by))
    return iw * ih / max(aw * ah + bw * bh - iw * ih, 1e-6)


def object_scale(dets, idx, Rw, Pw, Ki, zg, f, box, person_h=1.75):
    """Échelle (m par unité) : profondeur métrique d'un objet de taille connue (f × taille / pixels)
    comparée à la profondeur reconstruite de son point de contact au sol."""
    y0, y1, x0, x1 = box; pers, veh = [], []
    for fr, ds in dets:
        if fr not in idx:
            continue
        k = idx[fr]
        for c, sc, x, y, w, h in ds:
            if sc < 0.5 or x < x0 + 3 or x + w > x1 - 3 or y < y0 + 3 or y + h > y1 - 3:
                continue
            if c == 0:
                lying = w > 1.3 * h; size, real = (w, person_h) if lying else (h, person_h)
                v = y + h / 2 if lying else y + h
            elif c in VEHICULES:
                size, real, v = min(w, h), 1.6, y + h
            else:
                continue
            if size < 15:
                continue
            p = ray_ground(Rw[k], Pw[k], Ki, x + w / 2, v, zg)
            if p is None:
                continue
            z_u = (p - Pw[k]) @ Rw[k][2]
            if z_u <= 0:
                continue
            (pers if c == 0 else veh).append(f * real / size / z_u)
    use = pers if len(pers) >= 5 else pers + veh
    if len(use) < 5:
        return None, 0
    return float(np.median(use)), len(use)


def ray_ground(Rw, P, Ki, u, v, z):
    d = Rw.T @ (Ki @ np.array([u, v, 1.0]))
    if abs(d[2]) < 1e-6:
        return None
    lam = (z - P[2]) / d[2]
    return P + lam * d if lam > 0 else None

# ---------------------------------------------------------------- volumes automatiques
def auto_volumes(Xm, cell=2.0, min_h=1.6, min_pts=5, max_boxes=40):
    """Gros volumes : grille 2 m, hauteur = 90e centile des points, cellules > 1,6 m fusionnées en boîtes."""
    ok = np.isfinite(Xm).all(1); X = Xm[ok]
    lo = np.percentile(X[:, :2], 2, axis=0); hi = np.percentile(X[:, :2], 98, axis=0)
    nx, ny = (np.ceil((hi - lo) / cell).astype(int) + 1)
    if nx * ny > 40000:
        return []
    ix = np.clip(((X[:, 0] - lo[0]) / cell).astype(int), 0, nx - 1); iy = np.clip(((X[:, 1] - lo[1]) / cell).astype(int), 0, ny - 1)
    Hgt = np.zeros((nx, ny)); Cnt = np.zeros((nx, ny), int); Spr = np.zeros((nx, ny))
    order = np.lexsort((X[:, 2], iy, ix))
    keys = ix[order] * ny + iy[order]; zs = X[order, 2]
    for k in np.unique(keys):
        z = zs[keys == k]
        if len(z) >= min_pts:
            Hgt[k // ny, k % ny] = np.percentile(z, 90); Cnt[k // ny, k % ny] = len(z); Spr[k // ny, k % ny] = np.percentile(z, 90) - np.percentile(z, 10)
    # hauteur au-dessus du sol local (7 × 7 cellules) : un champ un peu penché ou lointain ne fait pas un volume
    Low = np.full((nx, ny), np.inf)
    for k in np.unique(keys):
        z = zs[keys == k]
        if len(z) >= min_pts:
            Low[k // ny, k % ny] = np.percentile(z, 5)
    from scipy.ndimage import minimum_filter
    Lg = minimum_filter(np.where(np.isfinite(Low), Low, np.inf), size=7, mode='nearest')
    Lg = np.where(np.isfinite(Lg), np.maximum(Lg, -1.0), 0.0)
    Hgt = np.where(Cnt > 0, Hgt - np.minimum(Lg, Hgt), 0.0)
    # un vrai volume (mur, voiture garée, poteau) a des points du bas jusqu'en haut ; un amas de bruit, non
    occ = (Hgt > min_h) & (Cnt >= 8) & ((Spr > 0.45 * Hgt) | (Hgt > 4))
    # fusion gloutonne en rectangles de hauteur voisine
    boxes = []; used = np.zeros_like(occ)
    for i in range(nx):
        for j in range(ny):
            if not occ[i, j] or used[i, j]:
                continue
            h0 = Hgt[i, j]; i2, j2 = i, j
            while i2 + 1 < nx and occ[i2 + 1, j] and not used[i2 + 1, j] and abs(Hgt[i2 + 1, j] - h0) < 2.5:
                i2 += 1
            def col_ok(jj):
                return all(occ[a, jj] and not used[a, jj] and abs(Hgt[a, jj] - h0) < 2.5 for a in range(i, i2 + 1))
            while j2 + 1 < ny and col_ok(j2 + 1):
                j2 += 1
            used[i:i2 + 1, j:j2 + 1] = True
            hh = float(np.max(Hgt[i:i2 + 1, j:j2 + 1])); npts = int(Cnt[i:i2 + 1, j:j2 + 1].sum())
            boxes.append(dict(e=float(lo[0] + (i + i2 + 1) / 2 * cell), n=float(lo[1] + (j + j2 + 1) / 2 * cell),
                              across=float((i2 - i + 1) * cell), along=float((j2 - j + 1) * cell), z0=0.0, z1=round(hh, 1),
                              az=0.0, kind='obstacle' if hh < 4 else 'building', npts=npts))
    # bruit (points isolés mal triangulés) : un vrai volume s'appuie sur beaucoup de points
    boxes = [b for b in boxes if b['npts'] >= (20 if b['kind'] == 'building' else 30) * max(1, b['along'] * b['across'] / 16) ** 0.5]
    boxes.sort(key=lambda b: -b['npts'] * b['along'] * b['across'])
    return boxes[:max_boxes]

# ---------------------------------------------------------------- planche de contrôle
def contact_sheet(frames, ids, boxes_by_frame, path, cols=4, w=400):
    tiles = []
    for i in ids:
        im = frames[i].copy()
        if i in boxes_by_frame:
            x, y, bw, bh = [int(v) for v in boxes_by_frame[i]]
            cv2.rectangle(im, (x, y), (x + bw, y + bh), (255, 79, 216), 3)
        cv2.putText(im, str(i), (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        h = int(im.shape[0] * w / im.shape[1]); tiles.append(cv2.resize(im, (w, h)))
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(path, np.vstack([np.hstack(tiles[k:k + cols]) for k in range(0, len(tiles), cols)]), [cv2.IMWRITE_JPEG_QUALITY, 80])

# ---------------------------------------------------------------- export mode sujet
def write_viewer(out, rows, points, scene, meta):
    vd = os.path.join(out, 'viewer', 'data'); os.makedirs(vd, exist_ok=True)
    open(os.path.join(vd, 'trajectory.json'), 'w').write('[\n' + ',\n'.join(json.dumps(r, separators=(',', ':')) for r in rows) + '\n]\n')
    open(os.path.join(vd, 'points.json'), 'w').write('[\n' + ',\n'.join(json.dumps(p, separators=(',', ':')) for p in points) + '\n]\n')
    json.dump(scene, open(os.path.join(vd, 'scene.json'), 'w'), ensure_ascii=False)
    json.dump(meta, open(os.path.join(vd, 'meta.json'), 'w'), ensure_ascii=False)


def subject_export(args, frames, times, C, subj, mob, box, t0, cache):
    import subject_mode
    n = len(frames); y0, y1, x0, x1 = box
    fr_s, bb = interp_track(subj, n)
    sbox = {int(a): tuple(b) for a, b in zip(fr_s, bb)}
    # focale : donnée, ou estimée par une reconstruction courte sur le meilleur morceau
    if args.hfov_known:
        f = ((x1 - x0) / 2) / math.tan(math.radians(args.hfov / 2)); fsrc = 'donnée'
    else:
        if 'f_short' not in C:
            segs = segments_from_continuity(C['cont'])
            a0, a1 = max(segs, key=lambda q: q[1] - q[0]) if segs else (0, n - 1)
            a1 = min(a1, a0 + 150)
            trs = [{k - a0: v for k, v in o.items() if a0 <= k <= a1} for o in C['tracks']]
            trs = [o for o in trs if len(o) >= 3]
            f0 = ((x1 - x0) / 2) / math.tan(math.radians(args.hfov / 2))
            R, _, _, _ = run_sfm_fast(trs, a1 - a0 + 1, f0, (x0 + x1) / 2, (y0 + y1) / 2)
            C['f_short'] = R.f; pickle.dump(C, open(cache, 'wb'))
        f = C['f_short']; fsrc = 'estimée'
    hfov = 2 * math.degrees(math.atan((x1 - x0) / 2 / f))
    log(f"{n} images, {times[-1] - times[0]:.1f} s, sujet : personne sur {min(1, len(subj['f']) * 3 / n):.0%} du plan, champ {hfov:.0f}° ({fsrc})")
    others = vehicle_tracks(C['dets'], x1 - x0)
    S = subject_mode.run(frames, times, C['tracks'], sbox, mob, box, f, args.person_height, log, others=others)
    tt = times - times[0]
    rows = [dict(t=round(float(tt[i]), 4), f=i, e=round(float(S['pos'][i, 0]), 3), n=round(float(S['pos'][i, 1]), 3),
                 u=round(float(S['z'][i]), 3), heading=round(float(S['yaw'][i] % 360), 2), pitch=round(float(S['pitch'][i]), 2),
                 roll=round(float(S['roll'][i]), 2)) for i in range(n)]
    sp = S['subj']; v = np.gradient(sp, tt, axis=0); hd = np.degrees(np.arctan2(v[:, 0], v[:, 1])) % 360
    vis = [int(i) for i in fr_s if i < n]
    mob_out = [dict(name='Sujet (personne)', kind='personne', subject=True, color='#ffd24f', height=args.person_height,
                    track=[dict(frame=i, e=round(float(sp[i, 0]), 2), n=round(float(sp[i, 1]), 2), heading=round(float(hd[i]), 1))
                           for i in vis])]
    mob_out += vehicle_mobiles(S['others'], times)
    L = float(np.sum(np.linalg.norm(np.diff(S['pos'], axis=0), axis=1)))
    Ls = float(np.sum([np.linalg.norm(sp[b] - sp[a]) for a, b in zip(vis[:-1], vis[1:]) if b - a <= 12]))
    meta = dict(name=args.name, source=args.source, mode='suivi du sujet', hfov=round(hfov, 2), aspect=round((x1 - x0) / (y1 - y0), 3),
                fps=args.fps, video_start=float(times[0]), video_end=float(times[-1]),
                scale_source=f"taille du personnage ({args.person_height} m), sol par l'horizon ou le défilement", default_scale=1, default_min_alt=3, default_slow=1,
                length_m=round(L, 1), acteur=args.subject_choice, vehicules=len(mob_out) - 1)
    meta['video_file'] = export_clip(args, os.path.join(args.out, 'viewer', 'data'))
    meta['video_offset'] = round(float(times[0] - args.start), 3)
    write_viewer(args.out, rows, [], dict(volumes=[], surfaces=[], lanes=[], mobiles=mob_out), meta)
    ids = list(np.linspace(0, n - 1, 8).astype(int))
    contact_sheet_h(frames, ids, sbox, S, box, f, os.path.join(args.out, 'controle.jpg'))
    res = dict(meta, frames=n, seconds=round(time.time() - t0, 1), subject_path_m=round(Ls, 1),
               distance_m=[round(float(S['D'].min()), 1), round(float(np.median(S['D'])), 1), round(float(S['D'].max()), 1)],
               camera_height_m=[round(float(S['z'].min()), 1), round(float(np.median(S['z'])), 1), round(float(S['z'].max()), 1)],
               horizon_found=round(float(S['ok_h'].mean()), 2))
    json.dump(res, open(os.path.join(args.out, 'resume.json'), 'w'), ensure_ascii=False, indent=1)
    log(f"caméra : {L:.0f} m en {tt[-1]:.0f} s, hauteur {res['camera_height_m']} m ; sujet : {Ls:.0f} m, distance {res['distance_m']} m (min, médiane, max)")
    log(f"terminé en {res['seconds']} s → {args.out}")


def contact_sheet_h(frames, ids, sbox, S, box, f, path, cols=4, w=400):
    """Planche de contrôle : boîte du sujet (rose), horizon estimé (cyan), distance."""
    y0, y1, x0, x1 = box; cx = (x0 + x1) / 2; cy = (y0 + y1) / 2; tiles = []
    for i in ids:
        im = frames[i].copy()
        if i in sbox:
            x, y, bw, bh = [int(v) for v in sbox[i]]; cv2.rectangle(im, (x, y), (x + bw, y + bh), (216, 79, 255), 3)
        yh = cy - f * np.tan(np.radians(-S['pitch'][i])); a = np.tan(np.radians(S['roll'][i]))
        cv2.line(im, (x0, int(yh + a * (x0 - cx))), (x1, int(yh + a * (x1 - cx))), (255, 220, 80), 2)
        cv2.putText(im, f"{i} d={S['D'][i]:.1f}m h={S['z'][i]:.1f}m", (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        tiles.append(cv2.resize(im, (w, int(im.shape[0] * w / im.shape[1]))))
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(path, np.vstack([np.hstack(tiles[k:k + cols]) for k in range(0, len(tiles), cols)]), [cv2.IMWRITE_JPEG_QUALITY, 80])

# ---------------------------------------------------------------- principal
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('input'); ap.add_argument('--name', default='Extrait')
    ap.add_argument('--source', default=''); ap.add_argument('--start', type=float, default=0.0)
    ap.add_argument('--end', type=float, default=None); ap.add_argument('--fps', type=float, default=12.0)
    ap.add_argument('--clip-start', type=float, default=0.0, help="début de l'extrait dans le fichier vidéo (s)")
    ap.add_argument('--clip-end', type=float, default=None, help="fin de l'extrait dans le fichier vidéo (s)")
    ap.add_argument('--out', default='sortie'); ap.add_argument('--max-width', type=int, default=960)
    ap.add_argument('--hfov', type=float, default=None, help="champ horizontal de l'objectif (deg) s'il est connu")
    ap.add_argument('--model', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'yolox.onnx'))
    ap.add_argument('--person-height', type=float, default=1.75)
    ap.add_argument('--lat', type=float, default=43.6108); ap.add_argument('--lon', type=float, default=3.8767)
    ap.add_argument('--redo', action='store_true')
    ap.add_argument('--force-sfm', action='store_true', help="reconstruction 3D même si un sujet est suivi")
    ap.add_argument('--ancien-suivi', action='store_true', help="reconstruction v3 (paires + ajustement global) au lieu du suivi v4")
    ap.add_argument('--acteur', default='auto', help="auto | aucun | u,v@t (point cliqué sur l'acteur, 0–1 dans l'image, t en s depuis le début de l'extrait)")
    args = ap.parse_args()
    args.hfov_known = args.hfov is not None
    if args.hfov is None:
        args.hfov = 50.0
    os.makedirs(args.out, exist_ok=True); cache = os.path.join(args.out, 'cache.pkl')
    t0 = time.time()
    C = {} if args.redo or not os.path.exists(cache) else pickle.load(open(cache, 'rb'))
    frames, times = load_frames(args)
    n = len(frames); H, W = frames[0].shape[:2]
    box = detect_letterbox(frames); y0, y1, x0, x1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    # 1. détections (une image sur trois) : sujet + masque des objets mobiles
    if 'dets' not in C or C.get('n') != n:
        from detect import Detector
        D = Detector(args.model)
        C = {'n': n, 'dets': [(i, D(frames[i])) for i in range(0, n, 3)]}
        pickle.dump(C, open(cache, 'wb'))
    dmap = {i: d for i, d in C['dets']}
    mob = {}
    for i in range(n):
        j = i - (i % 3); bx = [b[2:] for b in dmap.get(j, []) + dmap.get(j + 3, [])]
        mob[i] = bx
    # 2. suivi de points sur le décor fixe
    if 'tracks' not in C:
        mask = np.zeros((H, W), np.uint8); mask[y0 + 6:y1 - 6, x0 + 6:x1 - 6] = 255
        cl = cv2.createCLAHE(2.0, (8, 8))
        C['tracks'], C['cont'] = track_static([cl.apply(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)) for f in frames], mask, mob)
        pickle.dump(C, open(cache, 'wb'))
    # acteur : choisi par l'utilisateur (aucun / clic) ou détecté, mais sans en inventer
    seed = None
    if args.acteur not in ('auto', 'aucun'):
        try:
            pt, tr_ = args.acteur.split('@'); u_, v_ = map(float, pt.split(','))
            fs = int(np.argmin(np.abs(times - (args.start + float(tr_))))); seed = (fs, (u_ * W, v_ * H))
        except ValueError:
            log(f"acteur « {args.acteur} » illisible : détection automatique")
    subj0 = None; args.subject_choice = 'auto'
    if args.acteur == 'aucun':
        log("acteur : aucun (choisi) — reconstruction du décor"); args.subject_choice = 'aucun'
    elif seed is not None:
        subj0 = follow_subject(C['dets'], box, frames, seed=seed); args.subject_choice = 'clic'
        if subj0 is None:
            log("acteur cliqué : personne de détecté à cet endroit, analyse sans acteur"); args.subject_choice = 'aucun'
        else:
            log(f"acteur cliqué : {COCO_KEEP_GET(subj0['c'])} suivi sur {min(1, len(subj0['f']) * 3 / n):.0%} du plan (sorties du cadre comprises)")
    else:
        subj0 = follow_subject(C['dets'], box, frames)
        if subj0 is not None:
            hs = np.median([b[3] for b in subj0['b']]) / (y1 - y0); sc_ = float(np.median(subj0['s']))
            cover = min(1, len(subj0['f']) * 3 / n)
            log(f"acteur possible : personne sur {cover:.0%} du plan, taille {hs:.0%} de l'image, confiance {sc_:.2f}")
            if cover < 0.5 or hs < 0.12 or sc_ < 0.5:
                log("  pas assez net pour être sûr : analyse sans acteur (clique sur l'acteur si besoin)"); subj0 = None
    if subj0 is not None and COCO_KEEP_GET(subj0['c']) == 'personne' and not args.force_sfm and \
            min(1.0, len(subj0['f']) * 3 / n) >= (0.2 if seed is not None else 0.5):
        return subject_export(args, frames, times, C, subj0, mob, box, t0, cache)
    segs = segments_from_continuity(C['cont'])
    a0, a1 = max(segs, key=lambda q: q[1] - q[0]) if segs else (0, n - 1)
    if (a0, a1) != (0, n - 1):
        log(f"suivi interrompu (coupe, fumée ou flash) : morceaux {[(int(p), int(q)) for p, q in segs]} ; je garde {a0}–{a1}")
    sel = set(range(a0, a1 + 1))
    tracks = []
    for o in C['tracks']:
        oo = {f - a0: xy for f, xy in o.items() if f in sel}
        if len(oo) >= 3:
            tracks.append(oo)
    frames = frames[a0:a1 + 1]; times = times[a0:a1 + 1]; n = len(frames)
    C['dets_seg'] = [(i - a0, d) for i, d in C['dets'] if a0 <= i <= a1]
    log(f"{n} images, {times[-1] - times[0]:.1f} s ({times[0]:.1f}–{times[-1]:.1f} s), {W}x{H}")
    static = tracks
    # 3. reconstruction
    methode = 'v3' if args.ancien_suivi else 'v4'
    if C.get('sfm_seg') != (a0, a1) or C.get('sfm_methode', 'v3') != methode:
        C.pop('sfm', None)
    if 'sfm' not in C:
        f0 = ((x1 - x0) / 2) / math.tan(math.radians(args.hfov / 2))
        S4 = None
        if methode == 'v4':
            # suivi v4 : rotations d'abord (rotation pure reconnue), positions ensuite (rien d'inventé sans parallaxe)
            try:
                import suivi_v4
                S4 = suivi_v4.reconstruire(static, n, x1 - x0, cx, cy, hfov=args.hfov if args.hfov_known else None,
                                           hfov_defaut=args.hfov, log=log)
            except Exception as e:                                       # filet : l'ancienne méthode
                log(f"suivi v4 en échec ({type(e).__name__} : {e}) : ancienne méthode")
                S4 = None
            if S4 is None:
                methode = 'v3'
        if S4 is not None:
            I4 = S4['info']
            C['sfm'] = dict(cams=S4['cams'], X=S4['X'], f=S4['f'], med=I4['erreur_px'], nkeys=I4['images_cles'], nfb=0, v4=I4,
                            monde4={k: S4[k] for k in ('Pw', 'Rw', 'Xw', 'frames', 'ground_z', 'info', 'kref', 'up')})
        else:
            R, keys, med, nfb = run_sfm_fast(static, n, f0, cx, cy)
            C['sfm'] = dict(cams=dict(R.cams), X=np.array(list(R.X.values())), f=R.f, med=med, nkeys=len(keys), nfb=nfb)
        C['sfm_seg'] = (a0, a1); C['sfm_methode'] = methode
        pickle.dump(C, open(cache, 'wb'))
    S = C['sfm']; cams, X, f = S['cams'], S['X'], S['f']
    hfov = 2 * math.degrees(math.atan((x1 - x0) / 2 / f))
    if 'v4' in S:
        I4 = S['v4']
        log(f"reconstruction (suivi v4) : {n} images, {len(X)} points, erreur {S['med']:.2f} px, champ {hfov:.0f}° ({I4['focale']}), "
            f"{S['nkeys']} images clés dont {I4['rotation_pure']} en rotation pure")
    else:
        log(f"reconstruction : {len(cams)}/{n} images recalées, {len(X)} points, erreur {S['med']:.2f} px, champ {hfov:.0f}°, {S['nkeys']} images clés, {S['nfb']} secours")
    # 4. repère monde (verticale, dérive)
    Wd = build_world(frames, cams, X, f, cx, cy, box, log=lambda *a: None)
    if 'monde4' in S and S['monde4']['info'].get('verticale') == 'sol':
        # vue de dessus : les « lignes verticales » trouvées dans un champ ou une route vue d'en haut trompent ;
        # le grand plan du sol sous la caméra (vu par le suivi v4) est la vraie horizontale
        M4 = S['monde4']
        R0 = cv2.Rodrigues(np.asarray(cams[Wd['frames'][0]][0], float))[0]
        up_bw = Wd['Rw'][0][:, 2] @ R0
        ecart = math.degrees(math.acos(float(np.clip(up_bw @ M4['up'], -1, 1))))
        if ecart > 10 or Wd['info'].get('drift_deg', 0) > 10:
            log(f"verticale : sol vu de haut (écart de {ecart:.0f}° avec l'autre méthode) → repère du suivi v4")
            Wd = M4
    Pw, Rw, Xw, fl = Wd['Pw'], Wd['Rw'], Wd['Xw'], Wd['frames']
    zg = Wd['ground_z'] if Wd['ground_z'] is not None else ground_height(Xw)
    # 5. sujet
    tr_all = merge_fragments(link_tracks(C['dets_seg'], max_gap=9), W)
    if args.subject_choice == 'aucun':
        subj = None
    elif subj0 is not None:
        subj = dict(subj0, f=[a - a0 for a in subj0['f'] if a0 <= a <= a1], b=[b for a, b in zip(subj0['f'], subj0['b']) if a0 <= a <= a1])
        subj = subj if len(subj['f']) >= 4 else None
    else:
        subj = pick_subject([t for t in tr_all if len(t['f']) >= 4], n, W, H, box)
        if subj is not None and min(1.0, len(subj['f']) * 3 / n) < 0.3:
            subj = None
    Ki = np.linalg.inv(K_of(f, cx, cy)); idx = {fr: k for k, fr in enumerate(fl)}
    s_units = None; subject = None
    from detect import COCO_KEEP
    if subj is not None:
        fr_s, bb = interp_track(subj, n)
        feet, heights = [], []
        for fr, (x, y, w, h) in zip(fr_s, bb):
            if fr not in idx:
                continue
            k = idx[fr]; foot_cut = y + h >= y1 - 4
            p = ray_ground(Rw[k], Pw[k], Ki, x + w / 2, min(y + h, y1 - 1), zg)
            if p is None or foot_cut:
                continue
            feet.append((fr, p))
            if not foot_cut and y > y0 + 4:
                # hauteur : rayon du haut de la boîte coupé par la verticale au-dessus du pied
                d = Rw[k].T @ (Ki @ np.array([x + w / 2, y, 1.0])); hor = np.linalg.norm(p[:2] - Pw[k, :2])
                dh = np.linalg.norm(d[:2])
                if dh > 1e-6:
                    heights.append(Pw[k, 2] + d[2] * hor / dh - zg)
        if feet:
            dist = np.array([np.linalg.norm(p[:2] - Pw[idx[a], :2]) for a, p in feet])
            ok = dist < 4 * np.median(dist)
            feet = [fp for fp, o in zip(feet, ok) if o]
        if len(heights) >= 5:
            s_units = float(np.median(heights))
        if len(feet) < 5:
            feet = []
        subject = None if not feet else dict(cls=COCO_KEEP.get(subj['c'], 'objet'), frames=[int(a) for a, _ in feet],
                       pts=np.array([p for _, p in feet]), boxes={int(a): b for a, b in zip(fr_s, bb)},
                       cover=min(1.0, len(subj['f']) * 3 / n))
    # 6. échelle : taille connue des personnes et véhicules posés au sol, sinon hypothèse sur la hauteur caméra
    s_obj, n_obj = object_scale(C['dets_seg'], idx, Rw, Pw, Ki, zg, f, box, args.person_height)
    pitch_med = float(np.median(np.degrees(np.arcsin(np.clip(Rw[:, 2, 2], -1, 1)))))
    if s_obj is not None:
        s = s_obj; scale_src = f"taille des personnes et véhicules au sol ({n_obj} mesures)"
    elif subject is not None and subject['cls'] == 'personne' and s_units and s_units > 0:
        s = args.person_height / s_units; scale_src = f"taille du personnage ({args.person_height} m)"
    elif pitch_med < -20:
        s = 10.0 / max(np.median(Pw[:, 2] - zg), 1e-3); scale_src = "vue plongeante : caméra supposée à 10 m (à ajuster)"
    else:
        s = 1.6 / max(np.median(Pw[:, 2] - zg), 1e-3); scale_src = "caméra supposée à hauteur d'homme (1,6 m)"
    origin = np.array([Pw[0, 0], Pw[0, 1], zg])
    P = (Pw - origin) * s
    fwd, rgt, haut = Rw[:, 2, :], Rw[:, 0, :], -Rw[:, 1, :]
    pitch = np.degrees(np.arcsin(np.clip(fwd[:, 2], -1, 1))); roll = np.degrees(np.arcsin(np.clip(rgt[:, 2], -1, 1)))
    # cap : direction horizontale du regard ; caméra tournée vers le sol, c'est le haut de l'image qui la donne
    th = np.radians(pitch)[:, None]
    hz = fwd[:, :2] * np.cos(th) - haut[:, :2] * np.sin(th)
    yaw = np.degrees(np.unwrap(np.arctan2(hz[:, 0], hz[:, 1])))
    win = min(9, len(P) // 2 * 2 - 1)
    P, yaw, pitch, roll = (savgol_filter(a, win, 2, axis=0) for a in (P, yaw, pitch, roll))
    tt = times[np.array(fl)] - times[0]
    Xd = (Xw - origin) * s
    # sol recalé : la reconstruction dérive parfois en hauteur (route vue de haut) ; on mesure le sol
    # sous les points vus autour de chaque image et on exprime l'altitude par rapport à ce sol local
    kref = np.asarray(Wd['kref']); gl = np.full(len(P), np.nan)
    for k in range(len(P)):
        sel = np.abs(kref - k) <= 10
        if sel.sum() >= 30:
            z = Xd[sel, 2]; z = z[np.isfinite(z) & (z < P[k, 2])]
            if len(z) >= 30:
                gl[k] = np.percentile(z, 20)
    ok_g = np.isfinite(gl)
    if ok_g.sum() >= 10 and Wd['info'].get('vertical') in ('sol', 'roll'):          # décor ouvert (route, champ) : pas de toits
        gl = np.interp(np.arange(len(P)), np.where(ok_g)[0], gl[ok_g])
        gl = savgol_filter(medfilt(gl, min(31, len(P) // 2 * 2 - 1)), min(31, len(P) // 2 * 2 - 1), 1)
        if np.ptp(gl) > 0.8:
            log(f"  sol recalé : écart de {np.ptp(gl):.1f} m le long du trajet corrigé")
            P[:, 2] -= gl; Xd[:, 2] -= gl[np.clip(kref, 0, len(P) - 1)]
            scale_src += ", sol recalé"
    dd = np.linalg.norm(Xd - P.mean(0), axis=1); keep = np.isfinite(dd) & (dd < np.percentile(dd[np.isfinite(dd)], 95))
    # 7. sorties visionneuse
    vd = os.path.join(args.out, 'viewer', 'data'); os.makedirs(vd, exist_ok=True)
    rows = [dict(t=round(float(a), 4), e=round(float(p[0]), 3), n=round(float(p[1]), 3), u=round(float(p[2]), 3),
                 heading=round(float(h % 360), 2), pitch=round(float(q), 2), roll=round(float(r), 2))
            for a, p, h, q, r in zip(tt, P, yaw, pitch, roll)]
    open(os.path.join(vd, 'trajectory.json'), 'w').write('[\n' + ',\n'.join(json.dumps(r, separators=(',', ':')) for r in rows) + '\n]\n')
    kk = np.where(keep)[0]; kk = np.random.default_rng(0).choice(kk, min(9000, len(kk)), replace=False)
    cols = []
    for j in kk:
        fr = fl[Wd['kref'][j]]; rv, tv = cams[fr]
        pr, _ = project(X[j][None], np.hstack([rv, tv])[None], f, cx, cy)
        b, g, r = frames[fr][int(np.clip(pr[0, 1], 0, H - 1)), int(np.clip(pr[0, 0], 0, W - 1))]; cols.append((int(r), int(g), int(b)))
    open(os.path.join(vd, 'points.json'), 'w').write('[\n' + ',\n'.join(json.dumps([round(float(v), 2) for v in Xd[j]] + list(c), separators=(',', ':')) for j, c in zip(kk, cols)) + '\n]\n')
    mobiles = []
    if subject is not None:
        sp = (subject['pts'] - origin) * s
        if len(sp) >= 7:
            sp[:, :2] = savgol_filter(sp[:, :2], min(11, len(sp) // 2 * 2 - 1), 2, axis=0)
        v = np.gradient(sp[:, :2], times[np.array(subject['frames'])], axis=0)
        hd = np.degrees(np.arctan2(v[:, 0], v[:, 1])) % 360
        mobiles.append(dict(name=f"Sujet ({subject['cls']})", kind=subject['cls'], subject=True, color='#ff4fd8',
                            length=0.6, width=0.6, height=args.person_height if subject['cls'] == 'personne' else 1.5,
                            track=[dict(frame=int(a), e=round(float(p[0]), 2), n=round(float(p[1]), 2), heading=round(float(h), 1))
                                   for a, p, h in zip(subject['frames'], sp, hd)]))
    # véhicules : boîtes posées au sol (qui roulent ou garées)
    sboxes = subject['boxes'] if subject else {}
    placed = []
    for o in vehicle_tracks(C['dets_seg'], x1 - x0):
        if sboxes and np.mean([iou(b, sboxes[a]) > 0.4 for a, b in zip(o['f'], o['b']) if a in sboxes] or [0]) > 0.5:
            continue                                                         # c'est le sujet lui-même
        pts = []
        for a, (x, y, w, h) in zip(o['f'], o['b']):
            if a not in idx or y + h >= y1 - 3:
                continue
            p = ray_ground(Rw[idx[a]], Pw[idx[a]], Ki, x + w / 2, y + h, zg)
            if p is not None and np.linalg.norm(p - Pw[idx[a]]) < 80 / s:
                pts.append((a, (p[:2] - origin[:2]) * s))
        if len(pts) >= 3:
            placed.append(dict(o, pts=pts))
    mobiles += vehicle_mobiles(placed, times)
    vols = auto_volumes(Xd[keep])
    json.dump(dict(volumes=vols, surfaces=[], lanes=[], mobiles=mobiles), open(os.path.join(vd, 'scene.json'), 'w'), ensure_ascii=False)
    L = float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1)))
    meta = dict(name=args.name, source=args.source, hfov=round(hfov, 2), aspect=round((x1 - x0) / (y1 - y0), 3),
                fps=args.fps, video_start=float(times[0]), video_end=float(times[-1]), scale_source=scale_src,
                drift_deg=round(Wd['info'].get('drift_deg', 0), 1), length_m=round(L, 1), mode='reconstruction 3D')
    meta['video_file'] = export_clip(args, vd)
    meta['video_offset'] = round(float(times[0] - args.start), 3)
    json.dump(meta, open(os.path.join(vd, 'meta.json'), 'w'), ensure_ascii=False)
    # 8. résumé + planche de contrôle
    ids = list(np.linspace(0, n - 1, 8).astype(int))
    contact_sheet(frames, ids, subject['boxes'] if subject else {}, os.path.join(args.out, 'controle.jpg'))
    res = dict(meta, frames=n, registered=len(cams), points=int(len(X)), subject=subject['cls'] if subject else None,
               subject_cover=round(subject['cover'], 2) if subject else 0, scale_m_per_unit=round(s, 4),
               volumes=len(vols), seconds=round(time.time() - t0, 1),
               altitude=[round(float(P[:, 2].min()), 1), round(float(P[:, 2].max()), 1)])
    if subject is not None:
        sp = (subject['pts'] - origin) * s
        d = [np.linalg.norm(P[idx[fr]] - np.r_[p[:2], 1.2]) for fr, p in zip(subject['frames'], sp) if fr in idx]
        res['subject_distance_m'] = [round(float(np.min(d)), 1), round(float(np.median(d)), 1), round(float(np.max(d)), 1)]
        res['subject_path_m'] = round(float(np.sum(np.linalg.norm(np.diff(sp[:, :2], axis=0), axis=1))), 1)
    json.dump(res, open(os.path.join(args.out, 'resume.json'), 'w'), ensure_ascii=False, indent=1)
    log(f"échelle : {scale_src} ; trajet caméra {L:.1f} m, altitude {res['altitude'][0]}–{res['altitude'][1]} m")
    if subject is not None:
        log(f"sujet : {subject['cls']} présent sur {subject['cover']:.0%} du plan, parcourt {res['subject_path_m']} m ; distance caméra-sujet {res['subject_distance_m']} m (min, médiane, max)")
    log(f"{len(vols)} volumes ; terminé en {res['seconds']} s → {args.out}")


if __name__ == '__main__':
    main()
