"""
lieux.py — bibliothèque de lieux 3D : chaque lieu = un nom + une maquette (GLB, OBJ, PLY) calée sur la carte.

Rangement : analyses/_lieux/<slug>/modele.<ext> + lieu.json
  lieu.json = { nom, fichier, format, auto, visible, date, source,
                calage: { lat, lon, alt, rot, ech } }
Repère d'une maquette : x = est, y = haut, z = −nord, en mètres (celui des GLB géoréférencés, y = altitude NGF).
Placement sur la carte : point (x, z) = (0, 0) de la maquette posé en (lat, lon) ; tourné de `rot` degrés dans le sens
des aiguilles d'une montre vu de dessus ; agrandi `ech` fois ; relevé de `alt` mètres (altitude NGF = y × ech + alt).
Calage automatique quand le GLB porte origine_lat / origine_lon dans ses « extras » (GLB géoréférencés).
"""
import json, os, re, shutil, struct, time, unicodedata

FORMATS = ('.glb', '.obj', '.ply')
TAILLE_MAX = 400 << 20


def _slug(t):
    t = unicodedata.normalize('NFD', str(t)).encode('ascii', 'ignore').decode()
    return re.sub(r'[^A-Za-z0-9]+', '_', t).strip('_').lower()[:50] or 'lieu'


def _dossier(racine, slug):
    slug = os.path.basename(str(slug or ''))
    d = os.path.join(racine, slug)
    if not slug or slug.startswith(('_', '.')) or not os.path.isfile(os.path.join(d, 'lieu.json')):
        raise FileNotFoundError("lieu introuvable")
    return slug, d


def _num(v, defaut, bas, haut):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return defaut
    return min(max(v, bas), haut) if v == v else defaut


def calage_net(c, ancien=None):
    """Calage borné ; les valeurs absentes gardent l'ancien calage."""
    a = dict(lat=0.0, lon=0.0, alt=0.0, rot=0.0, ech=1.0)
    a.update(ancien or {})
    c = c or {}
    rot = _num(c.get('rot', a['rot']), a['rot'], -1e6, 1e6)
    return dict(lat=_num(c.get('lat', a['lat']), a['lat'], -90, 90), lon=_num(c.get('lon', a['lon']), a['lon'], -180, 180),
                alt=_num(c.get('alt', a['alt']), a['alt'], -1000, 9000), rot=((rot + 180) % 360) - 180,
                ech=_num(c.get('ech', a['ech']), a['ech'], 1e-4, 1e4))


def extras_glb(data):
    """Cherche origine_lat / origine_lon (et le nom) dans les « extras » du JSON d'un GLB, à n'importe quelle profondeur."""
    if data[:4] != b'glTF' or len(data) < 20:
        return {}
    n, typ = struct.unpack('<II', data[12:20])
    if typ != 0x4E4F534A:
        return {}
    try:
        js = json.loads(data[20:20 + n].decode('utf-8'))
    except Exception:
        return {}
    trouve = {}

    def fouiller(o, prof=0):
        if trouve or prof > 12:
            return
        if isinstance(o, dict):
            if 'origine_lat' in o and 'origine_lon' in o:
                trouve.update(o)
                return
            for v in o.values():
                fouiller(v, prof + 1)
        elif isinstance(o, list):
            for v in o[:200]:
                fouiller(v, prof + 1)
    for cle in ('asset', 'scenes', 'nodes', 'meshes', 'extras'):
        fouiller(js.get(cle))
    return trouve


def lister(racine):
    out = []
    if not os.path.isdir(racine):
        return out
    for d in sorted(os.listdir(racine)):
        p = os.path.join(racine, d, 'lieu.json')
        if d.startswith(('_', '.')) or not os.path.isfile(p):
            continue
        try:
            l = json.load(open(p, encoding='utf-8'))
        except Exception:
            continue
        f = os.path.join(racine, d, l.get('fichier', ''))
        if not os.path.isfile(f):
            continue
        l.update(slug=d, url=f"/analyses/_lieux/{d}/{l['fichier']}?v={int(os.path.getmtime(f))}", taille=os.path.getsize(f))
        out.append(l)
    return out


def ajouter(racine, nom_fichier, data, nom=''):
    """Range une maquette importée ; calage automatique si le GLB porte ses coordonnées."""
    ext = os.path.splitext(str(nom_fichier))[1].lower()
    if ext not in FORMATS:
        raise ValueError("format non pris en charge : GLB, OBJ ou PLY (un GLTF peut être converti en GLB)")
    if not data or len(data) > TAILLE_MAX:
        raise ValueError("fichier vide ou trop gros (400 Mo maximum)")
    if ext == '.glb' and data[:4] != b'glTF':
        raise ValueError("ce fichier .glb n'est pas un GLB valide")
    ex = extras_glb(data) if ext == '.glb' else {}
    nom = (str(nom).strip() or str(ex.get('nom') or '').strip() or os.path.splitext(os.path.basename(str(nom_fichier)))[0])[:80]
    base, k = _slug(nom), 1
    slug = base
    while os.path.exists(os.path.join(racine, slug)):
        k += 1
        slug = f"{base}_{k}"
    d = os.path.join(racine, slug)
    os.makedirs(d)
    fichier = 'modele' + ext
    with open(os.path.join(d, fichier), 'wb') as f:
        f.write(data)
    auto = 'origine_lat' in ex and 'origine_lon' in ex
    l = dict(nom=nom, fichier=fichier, format=ext[1:], auto=auto, visible=True, date=time.strftime('%d/%m/%Y %H:%M'),
             source=str(ex.get('source', ''))[:200], a_caler=not auto,
             calage=calage_net(dict(lat=ex.get('origine_lat'), lon=ex.get('origine_lon')) if auto else {}))
    json.dump(l, open(os.path.join(d, 'lieu.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    l.update(slug=slug)
    return l


def modifier(racine, slug, q):
    """Nom, visibilité, calage (q['calage']) ; « a_caler » tombe dès qu'un calage est enregistré."""
    slug, d = _dossier(racine, slug)
    p = os.path.join(d, 'lieu.json')
    l = json.load(open(p, encoding='utf-8'))
    if 'nom' in q and str(q['nom']).strip():
        l['nom'] = str(q['nom']).strip()[:80]
    if 'visible' in q:
        l['visible'] = bool(q['visible'])
    if isinstance(q.get('calage'), dict):
        l['calage'] = calage_net(q['calage'], l.get('calage'))
        l['a_caler'] = False
    json.dump(l, open(p, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    l.update(slug=slug)
    return l


def supprimer(racine, slug):
    slug, d = _dossier(racine, slug)
    shutil.rmtree(d)
    return dict(ok=True)
