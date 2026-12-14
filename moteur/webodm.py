"""
webodm.py — import d'un export WebODM en lieu 3D.

Accepte le zip « Tout télécharger » d'une tâche, la sauvegarde d'un projet (zips imbriqués compris) ou le zip du seul
dossier odm_texturing. On y prend :
  - la maquette texturée  odm_texturing/odm_textured_model_geo.obj (+ .mtl + textures) ;
  - son géoréférencement  odm_georeferencing/coords.txt (« WGS84 UTM 31N » puis le décalage est / nord).
Conversion :
  - UTM → latitude / longitude (WGS84), puis repère des lieux : x = est, y = altitude, z = −nord, en mètres autour du
    centre de la maquette (même sphère R = 6 378 137 m que la page Carte) ;
  - altitude recalée sur le relief IGN RGE ALTI (Géoplateforme) : l'altitude GPS des photos de drone est souvent fausse
    de 10 à 60 m ; le décalage est la médiane, sur les cases de 4 m les plus basses de la maquette, de (IGN − maquette) ;
  - textures réduites à 4 096 px et recompressées en JPEG, matières « unlit » (la lumière est déjà dans les photos) ;
  - un seul GLB, coordonnées dans asset.extras (origine_lat, origine_lon) : calage automatique par lieux.py.
Dépendances : numpy, opencv (déjà installés pour video2drone).
"""
import json, math, os, re, shutil, struct, tempfile, time, urllib.request, zipfile

import numpy as np

R_PAGE = 6378137.0          # sphère de la page Carte (relatif())
TEX_MAX = 4096
CASE = 4.0                  # m : cases du recalage d'altitude
API_ALTI = 'https://data.geopf.fr/altimetrie/1.0/calcul/alti/rest/elevation.json'


# ---------------------------------------------------------------- recherche dans l'export
def _norm(n):
    return n.replace('\\', '/')


def _ouvrir(chemin, tmp, log):
    """Renvoie (ZipFile, nom de l'OBJ) ; descend dans les zips imbriqués (sauvegarde de projet WebODM)."""
    zf = zipfile.ZipFile(chemin)
    obj = _choisir_obj(zf)
    if obj:
        return zf, obj
    for n in sorted(zf.namelist(), key=lambda n: -zf.getinfo(n).file_size):
        if not n.lower().endswith('.zip'):
            continue
        log(f"ouverture de {os.path.basename(_norm(n))}…")
        dest = os.path.join(tmp, f"z{len(os.listdir(tmp))}.zip")
        with zf.open(n) as s, open(dest, 'wb') as d:
            shutil.copyfileobj(s, d, 1 << 22)
        try:
            z2 = zipfile.ZipFile(dest)
        except zipfile.BadZipFile:
            continue
        obj = _choisir_obj(z2)
        if obj:
            return z2, obj
    raise ValueError("aucune maquette texturée (odm_textured_model_geo.obj) dans ce zip : dans WebODM, choisis "
                     "« Télécharger les ressources → Tout » sur la tâche terminée")


def _choisir_obj(zf):
    objs = [n for n in zf.namelist() if n.lower().endswith('.obj')]
    if not objs:
        return None
    def rang(n):
        b = os.path.basename(_norm(n)).lower()
        return (b == 'odm_textured_model_geo.obj', 'odm_texturing' in _norm(n).lower(), zf.getinfo(n).file_size)
    return max(objs, key=rang)


def _lire(zf, n):
    with zf.open(n) as f:
        return f.read()


def _voisin(zf, base_dir, rel):
    """Fichier rel cherché à côté de l'OBJ, puis n'importe où dans le zip (même nom)."""
    noms = {_norm(n): n for n in zf.namelist()}
    p = os.path.normpath(os.path.join(base_dir, rel)).replace('\\', '/')
    if p in noms:
        return noms[p]
    b = os.path.basename(_norm(rel)).lower()
    for k, n in noms.items():
        if os.path.basename(k).lower() == b:
            return n
    return None


def _georef(zf, obj):
    """(zone, sud, décalage est, décalage nord) depuis coords.txt (ou proj.txt), ou None."""
    racine = _norm(obj).lower().split('odm_texturing/')[0]
    noms = [n for n in zf.namelist() if os.path.basename(_norm(n)).lower() in ('coords.txt', 'proj.txt')]
    noms.sort(key=lambda n: (not _norm(n).lower().startswith(racine), os.path.basename(n).lower() != 'coords.txt'))
    zone = sud = None
    dec = (0.0, 0.0)
    for n in noms:
        t = _lire(zf, n).decode('utf-8', 'ignore')
        m = re.search(r'UTM\s*(\d{1,2})\s*([NS])', t, re.I) or re.search(r'zone=(\d{1,2})', t)
        if m and zone is None:
            zone = int(m.group(1))
            sud = (m.group(2).upper() == 'S') if m.lastindex and m.lastindex >= 2 else ('+south' in t)
        if os.path.basename(_norm(n)).lower() == 'coords.txt':
            lignes = [l.split() for l in t.splitlines() if l.strip()]
            if len(lignes) > 1:
                try:
                    dec = (float(lignes[1][0]), float(lignes[1][1]))
                except (ValueError, IndexError):
                    pass
        if zone is not None and n.lower().endswith('coords.txt'):
            break
    return None if zone is None else (zone, sud, dec[0], dec[1])


# ---------------------------------------------------------------- OBJ / MTL
def lire_obj(txt):
    V, T, F, FT, FM = [], [], [], [], []
    mats, cur, mtllib = [], -1, None
    nv = nt = 0
    for l in txt.splitlines():
        if not l or l[0] == '#':
            continue
        c = l[:2]
        if c == 'v ':
            p = l.split(); V.append((float(p[1]), float(p[2]), float(p[3]))); nv += 1
        elif c == 'vt':
            p = l.split(); T.append((float(p[1]), float(p[2]) if len(p) > 2 else 0.0)); nt += 1
        elif c == 'f ':
            p = l.split()[1:]
            vi, ti = [], []
            for q in p:
                s = q.split('/')
                a = int(s[0]); vi.append(a - 1 if a > 0 else nv + a)
                if len(s) > 1 and s[1]:
                    b = int(s[1]); ti.append(b - 1 if b > 0 else nt + b)
                else:
                    ti.append(-1)
            for k in range(1, len(vi) - 1):
                F.append((vi[0], vi[k], vi[k + 1])); FT.append((ti[0], ti[k], ti[k + 1])); FM.append(cur)
        elif l.startswith('usemtl'):
            nom = l[6:].strip()
            if nom not in mats:
                mats.append(nom)
            cur = mats.index(nom)
        elif l.startswith('mtllib'):
            mtllib = l[6:].strip()
    if not F:
        raise ValueError("maquette sans triangles")
    return (np.array(V, np.float64), np.array(T, np.float32).reshape(-1, 2), np.array(F, np.int64),
            np.array(FT, np.int64), np.array(FM, np.int64), mats, mtllib)


def lire_mtl(txt):
    out, cur = {}, None
    for l in txt.splitlines():
        p = l.strip().split(None, 1)
        if not p:
            continue
        if p[0] == 'newmtl' and len(p) > 1:
            cur = p[1].strip(); out[cur] = {}
        elif cur and p[0] == 'map_Kd' and len(p) > 1:
            out[cur]['tex'] = p[1].strip().split()[-1]
        elif cur and p[0] == 'Kd' and len(p) > 1:
            try:
                out[cur]['kd'] = [float(x) for x in p[1].split()[:3]]
            except ValueError:
                pass
    return out


# ---------------------------------------------------------------- géodésie
def utm_vers_latlon(E, N, zone, sud=False):
    """UTM WGS84 → latitude, longitude en degrés (formules de Snyder, précision millimétrique)."""
    a, f, k0 = 6378137.0, 1 / 298.257223563, 0.9996
    e2 = f * (2 - f); ep2 = e2 / (1 - e2); e1 = (1 - math.sqrt(1 - e2)) / (1 + math.sqrt(1 - e2))
    x = np.asarray(E, float) - 500000.0
    y = np.asarray(N, float) - (10000000.0 if sud else 0.0)
    mu = y / k0 / (a * (1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256))
    p1 = (mu + (3 * e1 / 2 - 27 * e1 ** 3 / 32) * np.sin(2 * mu) + (21 * e1 ** 2 / 16 - 55 * e1 ** 4 / 32) * np.sin(4 * mu)
          + (151 * e1 ** 3 / 96) * np.sin(6 * mu) + (1097 * e1 ** 4 / 512) * np.sin(8 * mu))
    s, c, t = np.sin(p1), np.cos(p1), np.tan(p1)
    C1, T1 = ep2 * c ** 2, t ** 2
    N1 = a / np.sqrt(1 - e2 * s ** 2); R1 = a * (1 - e2) / (1 - e2 * s ** 2) ** 1.5; D = x / (N1 * k0)
    lat = p1 - (N1 * t / R1) * (D ** 2 / 2 - (5 + 3 * T1 + 10 * C1 - 4 * C1 ** 2 - 9 * ep2) * D ** 4 / 24
                                + (61 + 90 * T1 + 298 * C1 + 45 * T1 ** 2 - 252 * ep2 - 3 * C1 ** 2) * D ** 6 / 720)
    lon = math.radians((zone - 1) * 6 - 180 + 3) + (D - (1 + 2 * T1 + C1) * D ** 3 / 6
                                                    + (5 - 2 * C1 + 28 * T1 - 3 * C1 ** 2 + 8 * ep2 + 24 * T1 ** 2) * D ** 5 / 120) / c
    return np.degrees(lat), np.degrees(lon)


def altitudes_ign(lat, lon, log):
    """Altitudes NGF (RGE ALTI) ; NaN là où l'IGN ne répond pas."""
    out = np.full(len(lat), np.nan)
    for k in range(0, len(lat), 150):
        la, lo = lat[k:k + 150], lon[k:k + 150]
        url = (f"{API_ALTI}?lon={'|'.join(f'{v:.7f}' for v in lo)}&lat={'|'.join(f'{v:.7f}' for v in la)}"
               "&resource=ign_rge_alti_wld&zonly=true")
        for essai in range(3):
            try:
                with urllib.request.urlopen(url, timeout=20) as r:
                    z = json.loads(r.read().decode())['elevations']
                z = np.array(z, float)
                z[z < -1000] = np.nan
                out[k:k + len(z)] = z
                break
            except Exception as e:
                if essai == 2:
                    log(f"relief IGN injoignable ({str(e)[:60]})")
                time.sleep(1)
    return out


# ---------------------------------------------------------------- GLB
def _jpeg(data, log):
    import cv2
    im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        return None
    h, w = im.shape[:2]
    if max(h, w) > TEX_MAX:
        k = TEX_MAX / max(h, w)
        im = cv2.resize(im, (max(1, int(w * k)), max(1, int(h * k))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 86])
    return buf.tobytes() if ok else None


def ecrire_glb(chemin, prims, extras, nom):
    """prims : liste de dict(pos (n,3) float32, uv (n,2) float32 ou None, idx (m,) uint32, jpg bytes ou None, kd)."""
    bin_ = bytearray()
    vues, acc, mats, texs, imgs, prim_js = [], [], [], [], [], []

    def ajouter(b, cible=None):
        while len(bin_) % 4:
            bin_.append(0)
        v = dict(buffer=0, byteOffset=len(bin_), byteLength=len(b))
        if cible:
            v['target'] = cible
        bin_.extend(b); vues.append(v)
        return len(vues) - 1

    for p in prims:
        pos = np.ascontiguousarray(p['pos'], np.float32)
        a_pos = len(acc)
        acc.append(dict(bufferView=ajouter(pos.tobytes(), 34962), componentType=5126, count=len(pos), type='VEC3',
                        min=pos.min(0).tolist(), max=pos.max(0).tolist()))
        attrs = dict(POSITION=a_pos)
        if p.get('uv') is not None:
            uv = np.ascontiguousarray(p['uv'], np.float32)
            attrs['TEXCOORD_0'] = len(acc)
            acc.append(dict(bufferView=ajouter(uv.tobytes(), 34962), componentType=5126, count=len(uv), type='VEC2'))
        idx = np.ascontiguousarray(p['idx'], np.uint32)
        a_idx = len(acc)
        acc.append(dict(bufferView=ajouter(idx.tobytes(), 34963), componentType=5125, count=len(idx), type='SCALAR'))
        m = dict(pbrMetallicRoughness=dict(metallicFactor=0.0, roughnessFactor=1.0), doubleSided=True)
        if p.get('jpg') and p.get('uv') is not None:
            imgs.append(dict(bufferView=ajouter(p['jpg']), mimeType='image/jpeg'))
            texs.append(dict(source=len(imgs) - 1, sampler=0))
            m['pbrMetallicRoughness']['baseColorTexture'] = dict(index=len(texs) - 1)
            m['extensions'] = {'KHR_materials_unlit': {}}
        else:
            kd = p.get('kd') or [0.75, 0.72, 0.66]
            m['pbrMetallicRoughness']['baseColorFactor'] = [*kd[:3], 1.0]
        mats.append(m)
        prim_js.append(dict(attributes=attrs, indices=a_idx, material=len(mats) - 1, mode=4))
    while len(bin_) % 4:
        bin_.append(0)
    js = dict(asset=dict(version='2.0', generator='video2drone webodm.py', extras=extras),
              scene=0, scenes=[dict(nodes=[0], extras=extras)], nodes=[dict(mesh=0, name=nom)],
              meshes=[dict(name=nom, primitives=prim_js)], materials=mats, accessors=acc, bufferViews=vues,
              buffers=[dict(byteLength=len(bin_))])
    if texs:
        js.update(textures=texs, images=imgs, samplers=[dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)],
                  extensionsUsed=['KHR_materials_unlit'])
    j = json.dumps(js, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    j += b' ' * ((4 - len(j) % 4) % 4)
    total = 12 + 8 + len(j) + 8 + len(bin_)
    with open(chemin, 'wb') as f:
        f.write(struct.pack('<4sII', b'glTF', 2, total))
        f.write(struct.pack('<I4s', len(j), b'JSON')); f.write(j)
        f.write(struct.pack('<I4s', len(bin_), b'BIN\x00')); f.write(bin_)


# ---------------------------------------------------------------- import
def importer(chemin, sortie_glb, nom='', log=print, recaler=True, nom_source=None):
    """Convertit l'export WebODM `chemin` (zip) en GLB `sortie_glb`. Renvoie les infos du lieu."""
    tmp = tempfile.mkdtemp(prefix='v2d_odm_')
    try:
        log("lecture du zip…")
        zf, obj = _ouvrir(chemin, tmp, log)
        base = os.path.dirname(_norm(obj))
        log(f"maquette : {_norm(obj)}")
        V, T, F, FT, FM, mats, mtllib = lire_obj(_lire(zf, obj).decode('utf-8', 'ignore'))
        log(f"{len(V):,} sommets ; {len(F):,} triangles".replace(',', ' '))
        mtl = {}
        n_mtl = _voisin(zf, base, mtllib) if mtllib else None
        if n_mtl:
            mtl = lire_mtl(_lire(zf, n_mtl).decode('utf-8', 'ignore'))
        geo = _georef(zf, obj)
        extras = dict(source='WebODM')
        if geo:
            zone, sud, de, dn = geo
            E = V[:, 0] + (0.0 if np.abs(V[:, 0]).max() > 1e5 else de)
            N = V[:, 1] + (0.0 if np.abs(V[:, 1]).max() > 1e5 else dn)
            lat, lon = utm_vers_latlon(E, N, zone, sud)
            lat0, lon0 = float((lat.min() + lat.max()) / 2), float((lon.min() + lon.max()) / 2)
            x = np.radians(lon - lon0) * R_PAGE * math.cos(math.radians(lat0))
            n = np.radians(lat - lat0) * R_PAGE
            z = V[:, 2].copy()
            log(f"géoréférencée : UTM {zone}{'S' if sud else 'N'}, centre {lat0:.6f}, {lon0:.6f}")
            dz, info_dz = 0.0, "altitude GPS des photos gardée"
            if recaler:
                log("recalage de l'altitude sur le relief IGN…")
                cx, cn = np.floor(x / CASE).astype(np.int64), np.floor(n / CASE).astype(np.int64)
                cle = (cx - cx.min()) * 1_000_003 + (cn - cn.min())
                ordre = np.lexsort((z, cle))
                prem = np.r_[True, cle[ordre][1:] != cle[ordre][:-1]]
                bas = ordre[prem]                      # sommet le plus bas de chaque case
                if len(bas) > 600:
                    bas = bas[np.linspace(0, len(bas) - 1, 600).astype(int)]
                ign = altitudes_ign(lat[bas], lon[bas], log)
                d = ign - z[bas]
                d = d[np.isfinite(d)]
                if len(d) >= 10:
                    m = np.median(d)
                    proches = d[np.abs(d - m) < 3.0]
                    dz = float(np.median(proches)) if len(proches) >= 5 else float(m)
                    dis = float(np.median(np.abs(proches - dz))) if len(proches) else float('nan')
                    info_dz = f"altitude recalée sur l'IGN : {dz:+.1f} m (écart typique {dis:.1f} m sur {len(d)} points)"
                else:
                    info_dz = "relief IGN indisponible : altitude GPS des photos gardée, à poser sur le sol dans la page Carte"
            log(info_dz)
            P = np.c_[x, z + dz, -n]
            extras.update(origine_lat=round(lat0, 8), origine_lon=round(lon0, 8),
                          repere='x = est, y = altitude NGF (m), z = −nord ; mètres', recalage=info_dz)
        else:
            log("pas de géoréférencement dans l'export : maquette à caler à la main")
            c = (V.min(0) + V.max(0)) / 2
            P = np.c_[V[:, 0] - c[0], V[:, 2] - V[:, 2].min(), -(V[:, 1] - c[1])]
        nom = (nom or os.path.splitext(os.path.basename(chemin))[0]).strip()[:80]
        extras['nom'] = nom
        tri = f"{len(F):,}".replace(',', ' ')
        extras['source'] = (f"WebODM ({nom_source or os.path.basename(chemin)}), {tri} triangles"
                            + (f" ; {extras.get('recalage')}" if extras.get('recalage') else ''))
        prims = []
        for mi in sorted(set(FM.tolist())):
            sel = FM == mi
            fv, ft = F[sel].ravel(), FT[sel].ravel()
            a_uv = len(T) > 0 and (ft >= 0).all()
            cle = fv * (len(T) + 1) + (ft + 1 if a_uv else 0)
            uniq, inv = np.unique(cle, return_inverse=True)
            prem = np.zeros(len(uniq), np.int64); prem[inv] = np.arange(len(cle))
            pos = P[fv[prem]].astype(np.float32)
            uv = None
            if a_uv:
                uv = T[ft[prem]].astype(np.float32); uv[:, 1] = 1.0 - uv[:, 1]
            nm = mats[mi] if 0 <= mi < len(mats) else ''
            info = mtl.get(nm, {})
            jpg = None
            if uv is not None and info.get('tex'):
                ni = _voisin(zf, base, info['tex'])
                if ni:
                    jpg = _jpeg(_lire(zf, ni), log)
            prims.append(dict(pos=pos, uv=uv, idx=inv.astype(np.uint32), jpg=jpg, kd=info.get('kd')))
            log(f"matière {len(prims)}/{len(set(FM.tolist()))} prête")
        ecrire_glb(sortie_glb, prims, extras, nom)
        log(f"GLB écrit : {os.path.getsize(sortie_glb) / 1048576:.1f} Mo")
        return extras
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    import sys
    print(importer(sys.argv[1], sys.argv[2], *(sys.argv[3:4] or [''])))
