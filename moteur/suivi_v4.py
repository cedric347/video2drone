#!/usr/bin/env python3
"""
suivi_v4.py — suivi 3D de la caméra « rotations d'abord, positions ensuite ».

Pourquoi : la reconstruction v3 (paires d'images + ajustement global) invente du déplacement quand la caméra tourne sur place
(pivot d'un drone, panoramique sur pied) et quand elle regarde le sol à la verticale. Vérifié sur le vol réel du 16/11 :
saut de 21 m pendant un pivot, 21 m de déplacement horizontal inventé pour 2,4 m réels.

Méthode :
  1. Entre images clés, deux modèles en concurrence : rotation pure (Kabsch sur les rayons, RANSAC) et géométrie
     essentielle. Si la parallaxe résiduelle est faible, c'est une rotation pure : la translation n'est pas observable,
     on ne l'invente pas.
  2. Focale : donnée, ou cherchée par balayage (les rotations pures la fixent bien), puis affinée.
  3. Rotations enchaînées d'image clé en image clé ; chaque image est rattachée à l'image clé précédente.
  4. Positions : rotations connues → système LINÉAIRE en (centres caméra, points 3D), avec un a priori de mouvement doux
     (vitesse et accélération faibles). Là où l'image ne dit rien (rotation pure), la caméra reste immobile.
     Moindres carrés repondérés : erreur angulaire, points aberrants écartés.
  5. Verticale : lignes verticales, plan du sol (vue de dessus), roulis nul (nacelle stabilisée), axe des pivots.
Sortie compatible avec drone_path.build_world (Pw, Rw, Xw, frames, ground_z, info, kref) + cams/X/f.
"""
import math

import numpy as np
import cv2
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsqr


# ---------------------------------------------------------------------------- outils
def rayons(px, f, cx, cy):
    r = np.c_[(px[:, 0] - cx) / f, (px[:, 1] - cy) / f, np.ones(len(px))]
    return r / np.linalg.norm(r, axis=1, keepdims=True)


def kabsch(a, b, w=None):
    """R tel que b ≈ R a (vecteurs unitaires en lignes)."""
    H = (a * (w[:, None] if w is not None else 1)).T @ b
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1, 1, d]) @ U.T


def ecart_angle(a, b):
    return np.arccos(np.clip(np.sum(a * b, axis=1), -1, 1))


def rotation_pure(ua, ub, seuil, iters=150, rng=None):
    """RANSAC à 2 rayons. Renvoie (R, inliers, résidu médian en radians)."""
    rng = rng or np.random.default_rng(0)
    n = len(ua)
    best = (None, np.zeros(n, bool))
    for _ in range(iters):
        i = rng.choice(n, 2, replace=False)
        R = kabsch(ua[i], ub[i])
        inl = ecart_angle(ua @ R.T, ub) < seuil
        if inl.sum() > best[1].sum():
            best = (R, inl)
    R, inl = best
    if R is None or inl.sum() < 8:
        return None, inl, np.inf
    for _ in range(2):
        R = kabsch(ua[inl], ub[inl])
        e = ecart_angle(ua @ R.T, ub)
        inl = e < seuil
    return R, inl, float(np.median(e[inl])) if inl.any() else np.inf


def essentielle(pa, pb, K, seuil_px):
    E, m = cv2.findEssentialMat(pa, pb, K, cv2.RANSAC, 0.999, seuil_px)
    if E is None or E.shape != (3, 3):
        return None, None, np.zeros(len(pa), bool)
    _, R, t, m2 = cv2.recoverPose(E, pa, pb, K, mask=m.copy())
    return R, t.ravel(), (m2.ravel() > 0)


def angle_R(R):
    return math.degrees(math.acos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


def slerp_R(Ra, Rb, s):
    rv, _ = cv2.Rodrigues(Rb @ Ra.T)
    Rs, _ = cv2.Rodrigues(rv * s)
    return Rs @ Ra


# ---------------------------------------------------------------------------- pistes
class Pistes:
    def __init__(self, tracks, n):
        self.tracks = tracks
        self.n = n
        self.par_image = [dict() for _ in range(n)]
        for t, o in enumerate(tracks):
            for f, xy in o.items():
                if 0 <= f < n:
                    self.par_image[f][t] = xy

    def communes(self, a, b):
        A, B = self.par_image[a], self.par_image[b]
        ids = [t for t in A if t in B]
        if not ids:
            return ids, np.zeros((0, 2)), np.zeros((0, 2))
        return ids, np.array([A[t] for t in ids], float), np.array([B[t] for t in ids], float)


def images_cles(P, n, flux_px=22.0, frac_min=0.5, ecart_max=12):
    cles = [0]
    for i in range(1, n):
        k = cles[-1]
        ids, a, b = P.communes(k, i)
        nk = max(len(P.par_image[k]), 1)
        flux = float(np.median(np.linalg.norm(b - a, axis=1))) if len(ids) else 1e9
        if flux >= flux_px or len(ids) < frac_min * nk or i - k >= ecart_max or len(ids) < 30:
            cles.append(i)
    if cles[-1] != n - 1:
        cles.append(n - 1)
    return sorted(set(cles))


# ---------------------------------------------------------------------------- paires
def sampson(E, xa, xb):
    Ex1 = xa @ E.T; Etx2 = xb @ E
    num = np.sum(xb * Ex1, 1) ** 2
    den = Ex1[:, 0] ** 2 + Ex1[:, 1] ** 2 + Etx2[:, 0] ** 2 + Etx2[:, 1] ** 2
    return np.sqrt(num / np.maximum(den, 1e-18))


def analyser_paire(P, a, b, f, cx, cy, rng=None):
    """Rotation pure ou déplacement ? On compare l'erreur médiane des deux modèles (en px)."""
    ids, pa, pb = P.communes(a, b)
    if len(ids) < 15:
        return None
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    ua, ub = rayons(pa, f, cx, cy), rayons(pb, f, cx, cy)
    Rr, inr, _ = rotation_pure(ua, ub, 2.0 / f, rng=rng)
    med_r = float(np.median(ecart_angle(ua @ Rr.T, ub))) * f if Rr is not None else np.inf
    Re, te, ine = essentielle(pa, pb, K, 1.5)
    med_e = np.inf
    if Re is not None and ine.sum() >= 12:
        E = np.array([[0, -te[2], te[1]], [te[2], 0, -te[0]], [-te[1], te[0], 0]]) @ Re
        xa = np.c_[(pa - [cx, cy]) / f, np.ones(len(pa))]; xb = np.c_[(pb - [cx, cy]) / f, np.ones(len(pb))]
        med_e = float(np.median(sampson(E, xa, xb))) * f
    if Rr is None and not np.isfinite(med_e):
        return None
    pure = med_r <= 1.0 or med_r <= 2.0 * med_e + 0.3 or not np.isfinite(med_e)
    R = Rr if pure else Re
    return dict(a=a, b=b, R=R, pure=bool(pure), med_r=med_r, med_e=med_e, n=len(ids), t=None if pure else te)


def chercher_focale(P, cles, cx, cy, largeur, log=print):
    """Champ horizontal par les rotations pures : l'erreur d'une rotation n'est nulle qu'avec la bonne focale.
    Renvoie (hfov, 'estimée') si des rotations nettes existent, sinon (None, 'inconnue')."""
    grille = np.arange(30, 112, 3.0)
    fs = (largeur / 2) / np.tan(np.radians(grille / 2))
    paires = list(zip(cles[:-1], cles[1:]))
    # paires plus longues aussi (plus de rotation)
    paires += [(cles[i], cles[min(i + 3, len(cles) - 1)]) for i in range(0, len(cles) - 3, 2)]
    rng = np.random.default_rng(1)
    courbes = []
    for a, b in paires:
        ids, pa, pb = P.communes(a, b)
        if len(ids) < 40:
            continue
        if len(ids) > 400:
            k = rng.choice(len(ids), 400, replace=False); pa, pb = pa[k], pb[k]
        meds, angs = [], []
        for f in fs:
            ua, ub = rayons(pa, f, cx, cy), rayons(pb, f, cx, cy)
            R, inl, _ = rotation_pure(ua, ub, 3.0 / f, iters=40, rng=rng)
            if R is None:
                meds.append(np.inf); angs.append(0); continue
            meds.append(float(np.median(ecart_angle(ua @ R.T, ub))) * f); angs.append(angle_R(R))
        meds = np.array(meds)
        j = int(np.argmin(meds))
        if meds[j] < 0.8 and angs[j] > 3.0 and 0 < j < len(fs) - 1:
            courbes.append(meds / meds[j])
    if len(courbes) < 3:
        log(f"  focale : pas assez de rotations nettes ({len(courbes)})")
        return None, 'inconnue'
    cout = np.sum(np.log(np.array(courbes)), axis=0)
    j = int(np.argmin(cout))
    h = grille[j]
    if 0 < j < len(grille) - 1:                                     # parabole
        y0, y1, y2 = cout[j - 1], cout[j], cout[j + 1]
        den = y0 - 2 * y1 + y2
        if den > 0:
            h = grille[j] + 0.5 * (y0 - y2) / den * (grille[1] - grille[0])
    log(f"  focale : champ {h:.1f}° d'après {len(courbes)} rotations nettes")
    return float(h), 'estimée'


# ---------------------------------------------------------------------------- positions à rotations connues
def positions(P, Rw2c, f, cx, cy, frames, lam_v=0.05, lam_a=10.0, lam_d=0.02, lam_z=0.5, max_obs=24, min_par_px=3.0,
              iters=3, log=print):
    """Centres caméra à rotations connues, sans inconnue de point (forme « LiGT », Cai et al. 2021, écrite en centres).
    - piste avec parallaxe : paire de base (l, r) → profondeur d_l = aᵀ(C_r − C_l) (linéaire), point X = C_l + d_l·D_l,
      qui doit être sur le rayon de chaque autre vue i : E_i·(X − C_i) = 0 (E_i ⟂ D_i) ; + a priori faible d_l ≈ D̄.
    - piste SANS parallaxe : elle dit que la caméra n'a pas bougé par rapport à la distance du point : on place le point
      à la distance typique D̄ et on demande E_i·(C_l + D̄·D_l − C_i) = 0. C'est ce qui empêche d'inventer un déplacement
      pendant un pivot.
    Échelle : D̄ = 1 (distance typique des points). C_0 = 0. Erreurs pondérées par 1/distance (≈ angle)."""
    n = len(frames)
    idx = {fr: k for k, fr in enumerate(frames)}
    Rs = np.array([Rw2c[fr] for fr in frames])
    par_min = min_par_px / f
    T_, L_, R_, I_, E_, Dl_, A_, typ = [], [], [], [], [], [], [], []
    for t, o in enumerate(P.tracks):
        frs = sorted(fr for fr in o if fr in idx)
        if len(frs) < 2:
            continue
        if len(frs) > max_obs:
            frs = [frs[i] for i in np.linspace(0, len(frs) - 1, max_obs).astype(int)]
        ks = np.array([idx[fr] for fr in frs])
        uv = np.array([o[fr] for fr in frs], float)
        d = np.einsum('nji,nj->ni', Rs[ks], np.c_[(uv[:, 0] - cx) / f, (uv[:, 1] - cy) / f, np.ones(len(ks))])
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        s0 = np.linalg.norm(np.cross(d[0], d), axis=1); r = int(np.argmax(s0))
        s1 = np.linalg.norm(np.cross(d[r], d), axis=1); l = int(np.argmax(s1))
        if l > r:
            l, r = r, l
        avec = s1[l] >= par_min
        if avec:
            nn = np.cross(d[l], d[r]); av = np.cross(d[r], nn) / (nn @ nn)
        else:
            l = 0; av = np.zeros(3)
        for i in range(len(ks)):
            if i == l:
                continue
            a1 = np.array([1.0, 0, 0]) if abs(d[i, 0]) < 0.9 else np.array([0, 1.0, 0])
            e1 = np.cross(d[i], a1); e1 /= np.linalg.norm(e1); e2 = np.cross(d[i], e1)
            T_.append(t); L_.append(ks[l]); R_.append(ks[r]); I_.append(ks[i]); E_.append((e1, e2))
            Dl_.append(d[l]); A_.append(av); typ.append(avec)
    if len(T_) < 30:
        return None
    T_ = np.array(T_); L_ = np.array(L_); R_ = np.array(R_); I_ = np.array(I_); E = np.array(E_)
    Dl = np.array(Dl_); A_ = np.array(A_); typ = np.array(typ)
    nobs = len(T_)
    DA = Dl[:, :, None] * A_[:, None, :]
    Gl = E @ (np.eye(3)[None] - DA); Gr = E @ DA; Gi = -E
    # pistes sans parallaxe : E_i (C_l − C_i) = −D̄ E_i D_l
    Gl[~typ] = E[~typ]; Gr[~typ] = 0
    cst = np.zeros((nobs, 2)); cst[~typ] = -np.einsum('nij,nj->ni', E[~typ], Dl[~typ])
    ut, first = np.unique(T_, return_index=True)
    fp = first[typ[first]]                                  # une ligne d'a priori de profondeur par piste à parallaxe
    dim = 3 * n                                             # C_0 inclus puis retiré

    def lignes(G, ks, rows0, wts):
        r = (rows0[:, None, None] + np.arange(G.shape[1])[None, :, None]) * np.ones((1, 1, 3), int)
        c = (3 * ks)[:, None, None] + np.arange(3)[None, None, :] + np.zeros((1, G.shape[1], 1), int)
        return r.ravel(), c.ravel(), (G * wts[:, None, None]).ravel()

    # a priori de mouvement
    pr, pc, pv, r0 = [], [], [], 0
    for ordre, lam, coefs in ((1, lam_v, (1.0, -1.0)), (2, lam_a, (1.0, -2.0, 1.0))):
        for k in range(ordre, n):
            for c in range(3):
                for dd, sgn in enumerate(coefs):
                    pr.append(r0); pc.append(3 * (k - dd) + c); pv.append(lam * sgn)
                r0 += 1
    Pm = coo_matrix((pv, (pr, pc)), shape=(r0, dim)).tocsr()
    w = np.ones(nobs); ok = np.ones(nobs, bool)
    for it in range(iters):
        q = np.nonzero(ok)[0]
        wq = w[q] * np.where(typ[q], 1.0, lam_z)
        rows0 = 2 * np.arange(len(q))
        rr, cc, vv = [], [], []
        for G, ks in ((Gl[q], L_[q]), (Gr[q], R_[q]), (Gi[q], I_[q])):
            a1, b1, c1 = lignes(G, ks, rows0, wq)
            rr.append(a1); cc.append(b1); vv.append(c1)
        nr = 2 * len(q)
        rhs = [(cst[q] * wq[:, None]).ravel()]
        # a priori de profondeur : aᵀ(C_r − C_l) = 1
        fq = fp[ok[fp]]
        rows = nr + np.arange(len(fq))
        for c in range(3):
            rr += [rows, rows]; cc += [3 * R_[fq] + c, 3 * L_[fq] + c]
            vv += [lam_d * A_[fq, c], -lam_d * A_[fq, c]]
        rhs.append(np.full(len(fq), lam_d)); nr += len(fq)
        Am = coo_matrix((np.concatenate(vv), (np.concatenate(rr), np.concatenate(cc))), shape=(nr, dim)).tocsr()
        bvec = np.concatenate(rhs)
        nd = max(len(q), 1)
        M = (Am.T @ Am).toarray() / nd + (Pm.T @ Pm).toarray() / n
        g = (Am.T @ bvec) / nd
        M, g = M[3:, 3:], g[3:]                             # C_0 = 0
        c = np.linalg.solve(M + 1e-12 * np.eye(dim - 3), g)
        C = np.vstack([np.zeros(3), c.reshape(-1, 3)])
        dl = np.where(typ, np.sum(A_ * (C[R_] - C[L_]), axis=1), 1.0)
        X = C[L_] + Dl * dl[:, None]
        V = X - C[I_]
        Di = np.cross(E[:, 0], E[:, 1])
        dist = np.linalg.norm(V, axis=1) + 1e-9
        ang = np.arccos(np.clip(np.sum(V * Di, axis=1) / dist, -1, 1)) * f
        devant = dl > 0
        base = ok & devant
        seuil = max(2.0, 3 * np.median(ang[base])) if base.any() else 3.0
        ok = devant & (ang < seuil)
        w = 1.0 / np.maximum(dist, 0.02)
        w /= np.median(w[ok]) if ok.any() else 1
        log(f"  positions (passe {it + 1}) : {typ[first].sum()} pistes avec parallaxe, {(~typ[first]).sum()} sans, "
            f"erreur médiane {np.median(ang[ok]):.2f} px, {ok.mean():.0%} gardées")
    pts, kref = [], []
    for t0, q0 in zip(ut, first):
        if typ[q0] and ok[q0]:
            pts.append(X[q0]); kref.append(L_[q0])
    return dict(C=C, X=np.array(pts).reshape(-1, 3), kref=np.array(kref), erreur_px=float(np.median(ang[ok])), pistes=ut)


# ---------------------------------------------------------------------------- affinage alterné
class Obs:
    """Observations utiles (pistes ≥ 3 images), rayons dans le repère caméra."""
    def __init__(self, P, n, f, cx, cy, max_pistes=6000, max_obs=30):
        sel = [t for t, o in enumerate(P.tracks) if len(o) >= 3]
        if len(sel) > max_pistes:
            sel = sorted(sel, key=lambda t: -len(P.tracks[t]))[:max_pistes]
        K_, J_, U_ = [], [], []
        for j, t in enumerate(sel):
            frs = sorted(P.tracks[t])
            if len(frs) > max_obs:
                frs = [frs[i] for i in np.linspace(0, len(frs) - 1, max_obs).astype(int)]
            for fr in frs:
                if fr < n:
                    K_.append(fr); J_.append(j); U_.append(P.tracks[t][fr])
        self.k = np.array(K_); self.j = np.array(J_); U = np.array(U_, float); self.uv = U
        b = np.c_[(U[:, 0] - cx) / f, (U[:, 1] - cy) / f, np.ones(len(U))]
        self.b = b / np.linalg.norm(b, axis=1, keepdims=True)
        self.m = len(sel); self.n = n; self.f = f; self.sel = sel
        self.ok = np.ones(len(self.k), bool)

    def monde(self, Rs):
        return np.einsum('nji,nj->ni', Rs[self.k], self.b)


def trianguler(O, Rs, C, w=None):
    """Point le plus proche de tous ses rayons (pondéré), pour chaque piste."""
    D = O.monde(Rs)
    w = np.ones(len(D)) if w is None else w
    w = w * O.ok
    Pm = np.eye(3)[None] - D[:, :, None] * D[:, None, :]                # projecteur ⟂ rayon
    A = np.zeros((O.m, 3, 3)); bb = np.zeros((O.m, 3))
    np.add.at(A, O.j, Pm * w[:, None, None])
    np.add.at(bb, O.j, np.einsum('nij,nj->ni', Pm, C[O.k]) * w[:, None])
    det = np.linalg.det(A)
    bon = det > 1e-12 * np.max(np.abs(det))
    X = np.zeros((O.m, 3))
    X[bon] = np.linalg.solve(A[bon], bb[bon][..., None])[..., 0]
    # conditionnement : angle de parallaxe minimal (valeur propre min)
    ev = np.linalg.eigvalsh(A)[:, 0] / np.maximum(np.bincount(O.j, weights=w, minlength=O.m), 1e-9)
    return X, bon & (ev > 1e-7)


def erreurs(O, Rs, C, X):
    V = X[O.j] - C[O.k]
    p = np.einsum('nij,nj->ni', Rs[O.k], V)
    d = np.linalg.norm(p, axis=1) + 1e-12
    ang = np.arccos(np.clip(np.sum(p * O.b, axis=1) / d, -1, 1))
    return ang * O.f, p[:, 2] > 0, d


def rotations_par_image(O, Rs, C, X, w):
    """Chaque orientation recalée sur les points (Kabsch rayons observés ↔ directions des points)."""
    V = X[O.j] - C[O.k]
    V = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-12)
    H = np.zeros((O.n, 3, 3))
    np.add.at(H, O.k, (V[:, :, None] * O.b[:, None, :]) * w[:, None, None])
    out = Rs.copy()
    cnt = np.bincount(O.k, weights=(w > 0).astype(float), minlength=O.n)
    for i in range(O.n):
        if cnt[i] < 12:
            continue
        U, _, Vt = np.linalg.svd(H[i])
        dd = np.sign(np.linalg.det(Vt.T @ U.T))
        out[i] = Vt.T @ np.diag([1, 1, dd]) @ U.T
    return out


def ajuster(O, Rs, C, X, f, cx, cy, lam_v=0.05, lam_a=10.0, focale_libre=True, nfev=25, log=print):
    """Ajustement de faisceaux final (erreur en pixels) avec les mêmes a priori de mouvement que le système linéaire,
    plus un a priori faible sur la distance des points (sinon les points sans parallaxe partent à l'infini et la
    caméra peut glisser). Repère : image 0 fixe ; échelle : une coordonnée du plus grand déplacement fixée."""
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix
    n, m = len(Rs), len(X)
    q = np.nonzero(O.ok)[0]
    k_, j_, uv = O.k[q], O.j[q], O.uv[q]
    vus = np.zeros(m, bool); vus[j_] = True
    first = np.full(m, n); np.minimum.at(first, j_, k_)
    dep = np.linalg.norm(X - C[np.minimum(first, n - 1)], axis=1)
    Dbar = float(np.median(dep[vus])) if vus.any() else 1.0
    nd = max(len(q), 1)
    s_pr = math.sqrt(nd / n) * f / Dbar                     # même poids relatif que le système linéaire
    # jauge d'échelle : la coordonnée la plus grande parmi les centres
    kk, ax = np.unravel_index(np.argmax(np.abs(C)), C.shape)
    fixe = np.zeros(3 * n, bool); fixe[:3] = True; fixe[3 * kk + ax] = True
    libres_c = np.nonzero(~fixe)[0]
    nw, nc, nx = 3 * (n - 1), len(libres_c), 3 * m
    nparam = nw + nc + nx + (1 if focale_libre else 0)

    def deplier(x):
        w = np.vstack([np.zeros(3), x[:nw].reshape(-1, 3)])
        cc = C.ravel().copy(); cc[libres_c] = x[nw:nw + nc]
        XX = x[nw + nc:nw + nc + nx].reshape(-1, 3)
        ff = f * x[-1] if focale_libre else f
        return w, cc.reshape(-1, 3), XX, ff

    def residus(x):
        w, Cc, XX, ff = deplier(x)
        Rk = np.einsum('nij,njk->nik', np.array([cv2.Rodrigues(v)[0] for v in w]), Rs)
        pc = np.einsum('nij,nj->ni', Rk[k_], XX[j_] - Cc[k_])
        z = np.maximum(pc[:, 2], 1e-6)
        r = np.c_[ff * pc[:, 0] / z + cx - uv[:, 0], ff * pc[:, 1] / z + cy - uv[:, 1]]
        r[pc[:, 2] <= 1e-6] = 30.0
        acc = (Cc[2:] - 2 * Cc[1:-1] + Cc[:-2]) * (lam_a * s_pr)
        vit = (Cc[1:] - Cc[:-1]) * (lam_v * s_pr)
        d = np.linalg.norm(XX[vus] - Cc[np.minimum(first[vus], n - 1)], axis=1)
        prof = 0.3 * np.log(np.maximum(d, 1e-6) / Dbar)
        return np.concatenate([r.ravel(), acc.ravel(), vit.ravel(), prof])

    # structure creuse du jacobien
    nr = 2 * len(q) + 3 * (n - 2) + 3 * (n - 1) + int(vus.sum())
    A = lil_matrix((nr, nparam), dtype=np.int8)
    colC = -np.ones(3 * n, int); colC[libres_c] = nw + np.arange(nc)
    rows = np.arange(len(q))
    for c in range(3):
        for rr in (2 * rows, 2 * rows + 1):
            mk = k_ > 0
            A[rr[mk], 3 * (k_[mk] - 1) + c] = 1
            cc = colC[3 * k_ + c]; mk2 = cc >= 0
            A[rr[mk2], cc[mk2]] = 1
            A[rr, nw + nc + 3 * j_ + c] = 1
    if focale_libre:
        A[:2 * len(q), nparam - 1] = 1
    r0 = 2 * len(q)
    for ordre, coefs in ((2, (1, -2, 1)), (1, (1, -1))):
        for k in range(n - ordre):
            for c in range(3):
                for d_ in range(len(coefs)):
                    cc = colC[3 * (k + d_) + c]
                    if cc >= 0:
                        A[r0, cc] = 1
                r0 += 1
    jv = np.nonzero(vus)[0]
    for i, jj in enumerate(jv):
        for c in range(3):
            A[r0 + i, nw + nc + 3 * jj + c] = 1
            cc = colC[3 * min(first[jj], n - 1) + c]
            if cc >= 0:
                A[r0 + i, cc] = 1
    x0 = np.concatenate([np.zeros(nw), C.ravel()[libres_c], X.ravel()] + ([np.ones(1)] if focale_libre else []))
    e0 = np.median(np.abs(residus(x0)[:2 * len(q)]))
    res = least_squares(residus, x0, jac_sparsity=A.tocsr(), method='trf', tr_solver='lsmr', x_scale='jac',
                        max_nfev=nfev, verbose=0)
    w, C2, X2, f2 = deplier(res.x)
    R2 = np.einsum('nij,njk->nik', np.array([cv2.Rodrigues(v)[0] for v in w]), Rs)
    e1 = np.median(np.abs(res.fun[:2 * len(q)]))
    log(f"  ajustement final : erreur médiane {e0:.2f} → {e1:.2f} px (par axe), focale ×{f2 / f:.3f}, {res.nfev} évaluations")
    return R2, C2, X2, f2


def affiner(P, Rw2c, C, f, cx, cy, tours=6, log=print, ajust=True, focale_libre=True, **kw):
    """Alterne : positions (rotations fixées) → points → rotations (points fixés). Erreur angulaire robuste."""
    n = len(Rw2c)
    O = Obs(P, n, f, cx, cy)
    Rs = np.array([Rw2c[i] for i in range(n)])
    hist = []
    for it in range(tours):
        X, bon = trianguler(O, Rs, C)
        ang, devant, d = erreurs(O, Rs, C, X)
        valide = bon[O.j] & devant
        med = float(np.median(ang[valide])) if valide.any() else np.inf
        O.ok = valide & (ang < max(2.0, 3 * med))
        w = O.ok.astype(float)
        Rs = rotations_par_image(O, Rs, C, X, w)
        pos = positions(P, {i: Rs[i] for i in range(n)}, f, cx, cy, list(range(n)), iters=2, log=lambda *a: None, **kw)
        if pos is None:
            break
        C = pos['C']
        hist.append(med)
        log(f"  affinage {it + 1} : erreur médiane {med:.2f} px, {O.ok.mean():.0%} gardées")
    X, bon = trianguler(O, Rs, C)
    ang, devant, d = erreurs(O, Rs, C, X)
    if ajust:
        # points mal conditionnés : à la distance typique le long de leur premier rayon (l'a priori de distance les tient)
        first0 = np.full(O.m, n); np.minimum.at(first0, O.j, O.k)
        dmed = float(np.median(np.linalg.norm(X[bon] - C[np.minimum(first0[bon], n - 1)], axis=1))) if bon.any() else 1.0
        mal = ~bon | ~np.isfinite(X).all(1)
        if mal.any():
            q0 = np.nonzero(O.k == first0[O.j])[0]
            q0 = q0[mal[O.j[q0]]]
            D0 = np.einsum('nji,nj->ni', Rs[O.k[q0]], O.b[q0])
            X[O.j[q0]] = C[O.k[q0]] + dmed * D0
        O.ok = O.ok & np.isfinite(ang)
        Rs, C, X, f = ajuster(O, Rs, C, X, f, cx, cy, focale_libre=focale_libre, log=log,
                              **{k: v for k, v in kw.items() if k in ('lam_v', 'lam_a')})
        bon = np.ones(O.m, bool)
        b = np.c_[(O.uv[:, 0] - cx) / f, (O.uv[:, 1] - cy) / f, np.ones(len(O.uv))]
        O.b = b / np.linalg.norm(b, axis=1, keepdims=True); O.f = f                  # rayons avec la focale ajustée
        ang, devant, d = erreurs(O, Rs, C, X)
    garde = bon & (np.bincount(O.j, weights=(devant & (ang < 3)).astype(float), minlength=O.m) >= 2)
    first = np.full(O.m, n); np.minimum.at(first, O.j, O.k)
    return Rs, C, X[garde], first[garde], float(np.median(ang[devant & bon[O.j]])), f


# ---------------------------------------------------------------------------- verticale
def plan_dominant(X, C, iters=1500, rng=None):
    rng = rng or np.random.default_rng(0)
    if len(X) < 30:
        return None, 0, 0
    ech = np.median(np.linalg.norm(X - np.median(C, axis=0), axis=1))
    seuil = 0.02 * ech
    best = (None, 0)
    for _ in range(iters):
        p = X[rng.choice(len(X), 3, replace=False)]
        nrm = np.cross(p[1] - p[0], p[2] - p[0]); l = np.linalg.norm(nrm)
        if l < 1e-9:
            continue
        nrm /= l
        inl = np.abs((X - p[0]) @ nrm) < seuil
        if inl.sum() > best[1]:
            best = (nrm, inl.sum(), p[0])
    if best[0] is None:
        return None, 0, 0
    nrm, k, p0 = best
    inl = np.abs((X - p0) @ nrm) < seuil
    Q = X[inl] - X[inl].mean(0)
    nrm = np.linalg.svd(Q, full_matrices=False)[2][2]
    cote = np.sign((C - X[inl].mean(0)) @ nrm)
    if np.mean(cote) < 0:
        nrm = -nrm
    return nrm, inl.mean(), float(np.mean(((C - X[inl].mean(0)) @ nrm) > 0))


def verticale(Rw2c, C, X, segs=None, K=None, log=print):
    """Choisit la verticale (dans le repère de la 1re caméra) parmi plusieurs indices."""
    n = len(Rw2c)
    droites = np.array([R[0] for R in Rw2c])           # axe x caméra (vers la droite) dans le monde
    hauts = np.array([-R[1] for R in Rw2c])            # axe « haut » de l'image dans le monde
    vals, vecs = np.linalg.eigh(droites.T @ droites / n)
    u_roulis = vecs[:, 0]
    if u_roulis @ hauts.mean(0) < 0:
        u_roulis = -u_roulis
    degenere = vals[1] < 0.02                          # la caméra n'a pas tourné autour de la verticale
    nrm, frac, cote = plan_dominant(X, C)
    regard = np.array([R[2] for R in Rw2c])            # axe optique dans le monde
    info = dict(roulis_valeurs=[round(float(v), 3) for v in vals])
    cands = []
    if nrm is not None and frac > 0.3 and cote > 0.9:
        # un grand plan sous la caméra (sol vu de haut, ou route) : on le prend s'il est compatible avec un roulis faible
        roul = float(np.degrees(np.max(np.abs(np.arcsin(np.clip(droites @ nrm, -1, 1))))))
        cands.append(('sol', nrm, frac, roul))
    if not degenere:
        cands.append(('roulis nul', u_roulis, 1.0, 0.0))
    choix = None
    for nom, u, frac, roul in cands:
        if nom == 'sol' and (roul < 25 or degenere):
            choix = (nom, u); break
    if choix is None and cands:
        choix = (cands[-1][0], cands[-1][1]) if not degenere else (cands[0][0], cands[0][1])
    if choix is None:
        # rien de fiable : haut de l'image de la 1re vue, en supposant une caméra presque horizontale
        choix = ('image', hauts[0])
    u = choix[1] / np.linalg.norm(choix[1])
    info['verticale'] = choix[0]
    tilt = np.degrees(np.arcsin(np.clip(regard @ u, -1, 1)))
    log(f"  verticale : {choix[0]} ; regard de {tilt.min():.0f}° à {tilt.max():.0f}°")
    return u, info


# ---------------------------------------------------------------------------- principal
def reconstruire(tracks, n, W, cx, cy, hfov=None, hfov_defaut=60.0, log=print, **reglages):
    P = Pistes(tracks, n)
    cles = images_cles(P, n)
    log(f"suivi v4 : {n} images, {len(cles)} images clés, {len(tracks)} pistes")
    if hfov is None:
        hfov, fsrc = chercher_focale(P, cles, cx, cy, W, log)
        if hfov is None:
            hfov, fsrc = hfov_defaut, 'supposée'
    else:
        fsrc = 'donnée'
    f = (W / 2) / math.tan(math.radians(hfov / 2))
    rng = np.random.default_rng(0)
    # 1. rotations entre images clés
    R = {0: np.eye(3)}
    pures, paires = [], []
    for a, b in zip(cles[:-1], cles[1:]):
        p = analyser_paire(P, a, b, f, cx, cy, rng)
        if p is None:                                    # trop peu de points communs : on garde l'orientation
            R[b] = R[a]; pures.append(True); continue
        R[b] = p['R'] @ R[a]
        pures.append(p['pure']); paires.append(p)
    # 2. chaque image entre deux images clés : rotation pure recalée si l'intervalle est une rotation pure,
    #    sinon interpolation (une rotation recalée absorberait le déplacement)
    Rw2c = {}
    pure_de = {a: p for (a, b), p in zip(zip(cles[:-1], cles[1:]), pures)}
    for i in range(n):
        k = max(c for c in cles if c <= i)
        if i == k:
            Rw2c[i] = R[k]; continue
        k2 = min(c for c in cles if c >= i)
        if pure_de.get(k, True):
            ids, pa, pb = P.communes(k, i)
            if len(ids) >= 15:
                Rr, inl, med = rotation_pure(rayons(pa, f, cx, cy), rayons(pb, f, cx, cy), 2.0 / f, iters=60, rng=rng)
                if Rr is not None:
                    Rw2c[i] = Rr @ R[k]; continue
        Rw2c[i] = slerp_R(R[k], R[k2], (i - k) / max(k2 - k, 1))
    npure = int(sum(pures))
    log(f"  rotations : {npure}/{len(pures)} intervalles en rotation pure, rotation totale {angle_R(Rw2c[n - 1] @ Rw2c[0].T):.0f}°")
    # 3. positions
    frames = list(range(n))
    pos = positions(P, Rw2c, f, cx, cy, frames, log=log, **reglages)
    if pos is None:
        return None
    # vue de dessus (sol plan qui remplit l'image) : l'ajustement final y échange inclinaison et glissement horizontal
    # (vérifié sur le vol réel : 2,7 m → 8,4 m de dérive) ; on garde alors la solution linéaire affinée
    nrm, frac, _ = plan_dominant(pos['X'], pos['C']) if len(pos['X']) >= 30 else (None, 0, 0)
    nadir = nrm is not None and frac > 0.25 and np.median(np.abs(np.array([Rw2c[i][2] for i in range(n)]) @ nrm)) > 0.87
    log(f"  plan dominant : {frac:.0%} des points" + (" — vue de dessus : pas d'ajustement final" if nadir else ""))
    Rs, C, X, kref, err, f = affiner(P, Rw2c, pos['C'], f, cx, cy, log=log, ajust=not nadir,
                                     focale_libre=(fsrc == 'supposée'), **reglages)
    hfov = 2 * math.degrees(math.atan(W / 2 / f))
    Rw2c = {i: Rs[i] for i in range(n)}
    pos.update(kref=kref, erreur_px=err)
    # 4. verticale et repère monde : z = haut, y = premier regard à l'horizontale
    up, info = verticale([Rw2c[i] for i in frames], C, X, log=log)
    fwd0 = Rw2c[0][2] - (Rw2c[0][2] @ up) * up
    if np.linalg.norm(fwd0) < 1e-3:                       # 1re image prise à la verticale : haut de l'image
        fwd0 = -Rw2c[0][1] - (-Rw2c[0][1] @ up) * up
    y = fwd0 / np.linalg.norm(fwd0); x = np.cross(y, up)
    A = np.vstack([x, y, up])                            # lignes = axes du monde dans le repère de calcul
    Pw = C @ A.T
    Xw = X @ A.T
    Rw = np.array([Rw2c[i] @ A.T for i in frames])
    # sol : plan dominant s'il est sous la caméra, sinon bas du nuage
    zs = Xw[:, 2]
    zg = float(np.percentile(zs[zs < np.median(Pw[:, 2])], 10)) if np.any(zs < np.median(Pw[:, 2])) else float(np.percentile(zs, 5))
    # caméras au format OpenCV (rvec, tvec) dans le repère de calcul, pour la couleur des points
    cams = {}
    for i in frames:
        rv, _ = cv2.Rodrigues(Rw2c[i])
        cams[i] = (rv.ravel(), -Rw2c[i] @ C[i])
    info.update(f=f, hfov=hfov, focale=fsrc, images_cles=len(cles), rotation_pure=npure, intervalles=len(pures),
                erreur_px=pos['erreur_px'], points=len(X), drift_deg=0.0,
                vertical={'sol': 'sol', 'roulis nul': 'roll'}.get(info['verticale'], 'image'))
    return dict(Pw=Pw, Rw=Rw, Xw=Xw, frames=frames, ground_z=zg, info=info, kref=pos['kref'], cams=cams, X=X, f=f, up=up)
