#!/usr/bin/env python3
"""
app.py — video2drone en local : une page d'accueil dans le navigateur, l'analyse sur ton PC,
la visionneuse 3D sur le résultat, et la carte pour poser le tracé à un endroit réel.
Lancé par lanceur.py (ou video2drone.exe) ; aucune donnée ne sort de l'ordinateur (sauf le téléchargement de l'extrait
si tu colles un lien, et les fonds de carte affichés par la page Carte).
"""
import hashlib, json, math, os, re, shutil, subprocess, sys, threading, time, unicodedata, uuid, webbrowser
import numpy as np
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from urllib.parse import urlparse, parse_qs, unquote

VERSION = '1.0.0'
FIGE = getattr(sys, 'frozen', False)                  # application empaquetée (.exe)
ICI = getattr(sys, '_MEIPASS', os.path.dirname(os.path.abspath(__file__)))   # code et pages (lecture seule)
MOTEUR = os.path.join(ICI, 'moteur')


def _dossier_donnees():
    """Analyses, vols et lieux 3D : à côté du code en développement, dans Documents\\video2drone pour l'application."""
    if os.environ.get('V2D_DONNEES'):
        return os.environ['V2D_DONNEES']
    if not FIGE:
        return ICI
    docs = os.path.join(os.path.expanduser('~'), 'Documents')
    if os.name == 'nt':                               # vrai dossier Documents (il peut être déplacé, ex. OneDrive)
        try:
            import ctypes
            from ctypes import wintypes
            class GUID(ctypes.Structure):
                _fields_ = [('a', wintypes.DWORD), ('b', wintypes.WORD), ('c', wintypes.WORD), ('d', ctypes.c_ubyte * 8)]
            fid = GUID(0xFDD39AD0, 0x238F, 0x46AF, (ctypes.c_ubyte * 8)(0xAD, 0xB4, 0x6C, 0x85, 0x48, 0x03, 0x69, 0xC7))
            ptr = ctypes.c_wchar_p()
            if ctypes.windll.shell32.SHGetKnownFolderPath(ctypes.byref(fid), 0, None, ctypes.byref(ptr)) == 0:
                docs = ptr.value
                ctypes.windll.ole32.CoTaskMemFree(ptr)
        except Exception:
            pass
    return os.path.join(docs if os.path.isdir(docs) else os.path.expanduser('~'), 'video2drone')


DONNEES = os.path.realpath(_dossier_donnees())
ANALYSES = os.path.join(DONNEES, 'analyses')
os.environ['V2D_ANALYSES'] = ANALYSES
VIDEOS = os.path.join(ANALYSES, '_videos')
LIEUX = os.path.join(ANALYSES, '_lieux')        # bibliothèque de lieux 3D
PORT = int(os.environ.get('V2D_PORT', '8765'))
os.makedirs(VIDEOS, exist_ok=True)
sys.path.insert(0, MOTEUR)
JOBS = {}


def cmd_moteur(script, *args):
    """Commande qui lance un script du moteur dans un processus à part (le .exe sait aussi le faire)."""
    if FIGE:
        return [sys.executable, '--moteur', script, *map(str, args)]
    return [sys.executable, '-u', os.path.join(MOTEUR, script), *map(str, args)]


def installer_exemples():
    """Premier lancement : copie les analyses d'exemple fournies avec l'application."""
    src = os.path.join(ICI, 'exemples')
    if not os.path.isdir(src):
        return
    for d in os.listdir(src):
        dest = os.path.join(ANALYSES, d)
        if not os.path.exists(dest) and not os.path.exists(os.path.join(ANALYSES, '_corbeille', d)):
            try:
                shutil.copytree(os.path.join(src, d), dest)
            except OSError:
                pass


def slugify(t):
    t = unicodedata.normalize('NFD', t).encode('ascii', 'ignore').decode()
    return re.sub(r'[^A-Za-z0-9]+', '_', t).strip('_').lower()[:60] or 'extrait'


def mmss(x):
    x = float(x); return f"{int(x // 60)}:{int(x % 60):02d}"


def lire_temps(v):
    """'3:44', '224', '3m44' → secondes."""
    v = str(v).strip().replace('m', ':').replace('s', '')
    if not v:
        return None
    parts = [float(p) for p in v.split(':')]
    s = 0.0
    for p in parts:
        s = s * 60 + p
    return s


def telecharger_extrait(job, url, debut, fin):
    """Télécharge seulement l'extrait (début → fin). Même lien et mêmes temps : on réutilise le fichier."""
    import yt_dlp, imageio_ffmpeg
    from yt_dlp.utils import download_range_func
    base = os.path.join(VIDEOS, "lien_" + hashlib.sha1(f"{url}|{debut}|{fin}".encode()).hexdigest()[:8])
    for f in os.listdir(VIDEOS):
        if f.startswith(os.path.basename(base) + '.') and not f.endswith('.part'):
            return os.path.join(VIDEOS, f), ''
    opts = dict(format='bv*[height<=720][ext=mp4]/bv*[height<=720]/b[height<=720]/b', outtmpl=base + '.%(ext)s',
                download_ranges=download_range_func(None, [(debut, fin)]), force_keyframes_at_cuts=True,
                ffmpeg_location=imageio_ffmpeg.get_ffmpeg_exe(), quiet=True, noprogress=True, noplaylist=True)
    job['lignes'].append("téléchargement de l'extrait…")
    with yt_dlp.YoutubeDL(opts) as y:
        info = y.extract_info(url, download=True)
    for f in os.listdir(VIDEOS):
        if f.startswith(os.path.basename(base)):
            return os.path.join(VIDEOS, f), info.get('title', '')
    raise RuntimeError("téléchargement introuvable")


def ffmpeg():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


INFOS = {}


def infos_lien(url):
    """Durée, titre et identifiant YouTube d'une vidéo en ligne, sans la télécharger (pour le curseur de l'accueil)."""
    url = url.strip()
    if not re.match(r'^https?://\S+$', url):
        raise ValueError("lien non reconnu")
    if url not in INFOS:
        import yt_dlp
        with yt_dlp.YoutubeDL(dict(quiet=True, no_warnings=True, noplaylist=True, skip_download=True)) as y:
            i = y.extract_info(url, download=False)
        INFOS[url] = dict(duree=i.get('duration'), titre=i.get('title', ''),
                          id=i.get('id') if i.get('extractor_key') == 'Youtube' else None)
    return INFOS[url]


def preparer_video(job, video, url, debut, fin):
    """Renvoie (fichier, décalage) : un extrait téléchargé commence à `debut`, un fichier déposé non."""
    if url:
        v, titre = telecharger_extrait(job, url, debut, fin)
        return v, 0.0, titre
    if not video or not os.path.isfile(video):
        raise FileNotFoundError("dépose une vidéo ou colle un lien")
    return video, debut, ''


def apercu(body):
    """Quelques images de l'extrait, pour cliquer sur l'acteur."""
    debut, fin = lire_temps(body.get('debut', '0')) or 0.0, lire_temps(body.get('fin', ''))
    if fin is None or fin <= debut:
        raise ValueError("indique une fin après le début (ex. 1:12)")
    job = dict(lignes=[])
    video, dec, titre = preparer_video(job, body.get('video'), body.get('url', '').strip(), debut, fin)
    cle = hashlib.sha1(f"{video}|{debut}|{fin}".encode()).hexdigest()[:8]
    dossier = os.path.join(ANALYSES, '_apercu', cle); os.makedirs(dossier, exist_ok=True)
    images = []
    for k in range(8):
        t = (fin - debut) * (k + 0.5) / 8
        jpg = os.path.join(dossier, f"{k}.jpg")
        if not os.path.exists(jpg):
            subprocess.run([ffmpeg(), '-v', 'error', '-y', '-ss', f"{dec + t:.2f}", '-i', video, '-frames:v', '1',
                            '-vf', 'scale=960:-2', '-q:v', '4', jpg], check=True)
        images.append(dict(t=round(t, 2), src=f"/analyses/_apercu/{cle}/{k}.jpg"))
    return dict(video=video, titre=titre, images=images)


def lancer_analyse(job, video, url, debut, fin, nom, acteur='auto'):
    try:
        titre = ''
        if url:
            video, _, titre = preparer_video(job, video if video and os.path.isfile(video) and os.path.dirname(os.path.abspath(video)) == os.path.abspath(VIDEOS) else None, url, debut, fin)
            clip0, clip1 = 0.0, fin - debut          # le fichier téléchargé commence à `debut`
        else:
            clip0, clip1 = debut, fin
        nom = nom or titre or os.path.splitext(os.path.basename(video))[0]
        nom_complet = f"{nom} ({mmss(debut)}–{mmss(fin)})"
        slug = slugify(nom) + f"_{int(debut // 60)}m{int(debut % 60):02d}-{int(fin // 60)}m{int(fin % 60):02d}"
        out = os.path.join(ANALYSES, slug)
        os.makedirs(out, exist_ok=True)
        cmd = cmd_moteur('video2drone.py', video, '--clip-start', clip0, '--clip-end', clip1, '--start', debut,
                         '--name', nom_complet, '--source', url or video, '--out', out,
                         '--model', os.path.join(MOTEUR, 'yolox.onnx'), '--acteur', acteur)
        json.dump(dict(video=os.path.abspath(video), url=url, debut=debut, fin=fin, acteur=acteur),
                  open(os.path.join(out, 'source.json'), 'w', encoding='utf-8'), ensure_ascii=False)
        env = dict(os.environ, PYTHONIOENCODING='utf-8')
        job['lignes'].append(f"analyse de « {nom_complet} »…")
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', env=env, cwd=MOTEUR)
        for ligne in p.stdout:
            ligne = ligne.rstrip()
            if ligne:
                job['lignes'].append(ligne)
        if p.wait() != 0:
            raise RuntimeError("l'analyse a échoué (détail ci-dessus)")
        job.update(fini=True, ok=True, url=f"/analyses/{slug}/viewer/index.html")
    except Exception as e:
        job['lignes'].append(f"ERREUR : {e}")
        job.update(fini=True, ok=False)


def mission_optimisee(q):
    """Mission Litchi optimisée. inclinaison et dévers du tracé (page Carte), KML des waypoints en plus."""
    import litchi_mission as LM
    dossier = os.path.join(ANALYSES, os.path.basename(str(q['slug'])))
    traj = os.path.join(dossier, 'viewer', 'data', 'trajectory.json')
    if not os.path.exists(traj):
        raise FileNotFoundError("trajectoire introuvable")
    brute = LM.charger_trajectoire(traj)
    inc, dev = float(q.get('inclinaison') or 0), float(q.get('devers') or 0)
    if inc or dev:
        import carte_placement as CP
        brute = CP.incliner(brute, inc, dev)
    haut = float(q.get('hauteur') or 0)
    if haut:                                            # tracé relevé (ou abaissé) d'un bloc, en mètres réels
        brute = brute.copie(P=brute.P + np.array([0.0, 0.0, haut / max(float(q['echelle']), 1e-6)]))
    temps = 'auto' if float(q.get('temps', 1)) <= 1.0 else float(q['temps'])
    drone, tol = LM.Drone(), LM.Tolerances()
    alt = float(q.get('altmin', 2.0))
    placee, cible, alertes, f, _ = LM.preparer(brute, float(q['echelle']), float(q['cap']), temps, drone, alt)
    m, sim, sc, det = LM.planifier(cible, drone, tol, 99, True, alt_min=alt)
    lat, lon = float(q['lat']), float(q['lon'])
    tmp = os.path.join(ANALYSES, f"_mission_{uuid.uuid4().hex[:6]}")
    LM.ecrire_csv(m, tmp + '.csv', lat, lon)
    nom = ''
    mp = os.path.join(dossier, 'viewer', 'data', 'meta.json')
    if os.path.exists(mp):
        nom = json.load(open(mp, encoding='utf-8')).get('name', '')
    LM.ecrire_kml(m, tmp + '.kml', lat, lon, (nom or 'Mission').replace('&', 'et').replace('<', '').replace('>', ''))
    csv_txt = open(tmp + '.csv', encoding='utf-8').read(); kml_txt = open(tmp + '.kml', encoding='utf-8').read()
    os.remove(tmp + '.csv'); os.remove(tmp + '.kml')
    al = [a['message'] for a in alertes + LM.verifier_mission(m)]
    res = dict(csv=csv_txt, kml=kml_txt, verdict=sc['verdict'], waypoints=len(m), facteur=float(f), alertes=al,
               duree_vol=sc.get('duree_vol_total_s'))
    if q.get('simulation'):
        # vol simulé de la mission (ce que fera le drone), échantillonné à 10 Hz, pour le test sur la carte
        tt, X = sim['t'], sim['X']
        ts = np.arange(0.0, float(tt[-1]) + 1e-9, 0.1)
        P = np.stack([np.interp(ts, tt, X[:, k]) for k in range(3)], axis=1)
        res['sim'] = dict(dt=0.1, P=np.round(P, 2).tolist(), cap=np.round(np.interp(ts, tt, sim['cap']), 1).tolist(),
                          nac=np.round(np.interp(ts, tt, sim['nacelle']), 1).tolist(), wp=np.round(m.P, 2).tolist(),
                          t_plan=[round(float(sim['t_bord'][m.i_deb]), 2), round(float(sim['t_bord'][m.i_fin % len(m)]), 2)])
    return res


TUILES = dict(
    satellite='https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
    ign='https://data.geopf.fr/wmts?SERVICE=WMTS&REQUEST=GetTile&VERSION=1.0.0&LAYER=ORTHOIMAGERY.ORTHOPHOTOS&STYLE=normal'
        '&TILEMATRIXSET=PM&FORMAT=image/jpeg&TILEMATRIX={z}&TILEROW={y}&TILECOL={x}',
    plan='https://tile.openstreetmap.org/{z}/{x}/{y}.png')
_ORTHO = ('https://data.geopf.fr/wmts?SERVICE=WMTS&REQUEST=GetTile&VERSION=1.0.0&LAYER={c}&STYLE=normal&TILEMATRIXSET=PM'
          '&FORMAT=image/jpeg&TILEMATRIX={z}&TILEROW={y}&TILECOL={x}')
# photo la plus récente : chaque tuile vient de la première source qui la couvre (les « express » IGN ne couvrent pas tout)
RECENTES = [_ORTHO.replace('{c}', c) for c in ('ORTHOIMAGERY.ORTHOPHOTOS.RVB-EXPRESS.2026', 'ORTHOIMAGERY.ORTHOPHOTOS.ORTHO-EXPRESS.2025',
                                                 'ORTHOIMAGERY.ORTHOPHOTOS.ORTHO-EXPRESS.2024', 'ORTHOIMAGERY.ORTHOPHOTOS')] + [TUILES['satellite']]


def tuile(f, z, x, y):
    """Tuile de fond de carte pour le sol de la vue caméra (même origine que la page : utilisable en 3D),
    gardée dans analyses/_tuiles pour ne la télécharger qu'une fois."""
    z, x, y = int(z), int(x), int(y)
    if (f not in TUILES and f != 'recent') or not 0 <= z <= 20 or not (0 <= x < 2 ** z and 0 <= y < 2 ** z):
        raise ValueError("tuile invalide")
    chemin = os.path.join(ANALYSES, '_tuiles', f, str(z), str(x), str(y))
    if not os.path.exists(chemin):
        import urllib.request
        data = None
        for modele in (RECENTES if f == 'recent' else [TUILES[f]]):
            try:
                req = urllib.request.Request(modele.format(z=z, x=x, y=y), headers={'User-Agent': 'video2drone/3.4 (usage personnel)'})
                d = urllib.request.urlopen(req, timeout=15).read()
            except Exception:
                continue
            if f != 'recent' or len(d) > 2500:          # une tuile presque vide = zone pas encore couverte
                data = d
                break
        if data is None:
            raise FileNotFoundError("tuile indisponible")
        os.makedirs(os.path.dirname(chemin), exist_ok=True)
        open(chemin, 'wb').write(data)
    data = open(chemin, 'rb').read()
    return data, 'image/png' if data[:4] == b'\x89PNG' else 'image/jpeg'


def placement(slug, q=None):
    """Lit (q=None) ou enregistre le placement sur la carte d'une analyse (analyses/<slug>/placement.json)."""
    import carte_placement as CP
    dossier = os.path.join(ANALYSES, os.path.basename(str(slug)))
    if not slug or str(slug).startswith('_') or not os.path.isdir(dossier):
        raise FileNotFoundError("analyse introuvable")
    return CP.lire_placement(dossier) if q is None else CP.ecrire_placement(dossier, q)


def relief_analyse(slug, q=None):
    """Relief LiDAR HD autour du départ : lit le relief déjà chargé (q=None) ou le charge."""
    import carte_placement as CP
    dossier = os.path.join(ANALYSES, os.path.basename(str(slug)))
    if not slug or str(slug).startswith('_') or not os.path.isdir(dossier):
        raise FileNotFoundError("analyse introuvable")
    if q is None:
        mp = os.path.join(dossier, 'relief', 'relief.json')
        return json.load(open(mp, encoding='utf-8')) if os.path.exists(mp) else {}
    return CP.relief(dossier, float(q['lat']), float(q['lon']), float(q.get('rayon', 250)), bool(q.get('forcer')))


def octets_lidar(url, plage):
    """Relais du nuage de points LiDAR HD (fichiers COPC de l'IGN) par plages d'octets, gardées sur le disque :
    le deuxième chargement d'un même endroit ne télécharge plus rien."""
    from urllib.parse import urlparse as up
    import urllib.request
    p = up(url)
    if p.scheme not in ('http', 'https') or p.hostname != 'data.geopf.fr' or not p.path.endswith('.copc.laz'):
        raise ValueError("adresse refusée")
    m = re.match(r'bytes=(\d+)-(\d+)$', plage or '')
    if not m:
        raise ValueError("plage d'octets manquante")
    a, b = int(m.group(1)), int(m.group(2))
    if b < a or b - a > (64 << 20):
        raise ValueError("plage d'octets invalide")
    url = 'https://' + url.split('://', 1)[1]
    cle = hashlib.sha1(f"{url}|{a}-{b}".encode()).hexdigest()
    chemin = os.path.join(ANALYSES, '_lidar', cle[:2], cle)
    if not os.path.exists(chemin):
        req = urllib.request.Request(url, headers={'User-Agent': 'video2drone/3.4 (usage personnel)', 'Range': f'bytes={a}-{b}'})
        data = urllib.request.urlopen(req, timeout=60).read()
        os.makedirs(os.path.dirname(chemin), exist_ok=True)
        with open(chemin + '.part', 'wb') as f:
            f.write(data)
        os.replace(chemin + '.part', chemin)
    data = open(chemin, 'rb').read()
    return data, a, a + len(data) - 1


def liste_analyses():
    out = []
    for d in os.listdir(ANALYSES):
        if d.startswith('_') or not os.path.isdir(os.path.join(ANALYSES, d)):
            continue
        mp = os.path.join(ANALYSES, d, 'viewer', 'data', 'meta.json')
        ok = os.path.exists(mp)
        m = json.load(open(mp, encoding='utf-8')) if ok else {}
        t = os.path.getmtime(mp if ok else os.path.join(ANALYSES, d))
        out.append(dict(slug=d, nom=m.get('name', d.replace('_', ' ')), mode=m.get('mode', 'reconstruction 3D') if ok else 'inachevée',
                        url=f"/analyses/{d}/viewer/index.html" if ok else None, t=t,
                        place=os.path.exists(os.path.join(ANALYSES, d, 'placement.json')),
                        date=time.strftime('%d/%m/%Y %H:%M', time.localtime(t))))
    return sorted(out, key=lambda a: a['t'], reverse=True)


def supprimer(slug):
    """Supprime définitivement une analyse, et sa copie de la vidéo si aucune autre analyse ne s'en sert."""
    slug = os.path.basename(str(slug))
    dossier = os.path.join(ANALYSES, slug)
    if not slug or slug.startswith('_') or not os.path.isdir(dossier):
        raise FileNotFoundError("analyse introuvable")
    video = None
    sp = os.path.join(dossier, 'source.json')
    if os.path.exists(sp):
        video = json.load(open(sp, encoding='utf-8')).get('video')
    shutil.rmtree(dossier)
    supprime_video = False
    if video and os.path.dirname(os.path.abspath(video)) == os.path.abspath(VIDEOS) and os.path.isfile(video):
        autres = []
        for d in os.listdir(ANALYSES):
            q = os.path.join(ANALYSES, d, 'source.json')
            if os.path.exists(q):
                autres.append(os.path.abspath(json.load(open(q, encoding='utf-8')).get('video', '')))
        if os.path.abspath(video) not in autres:
            os.remove(video); supprime_video = True
    return dict(ok=True, video_supprimee=supprime_video)


def importer_webodm(job, zip_tmp, nom_fichier, nom):
    """Tâche de fond : zip WebODM → GLB géoréférencé, altitude recalée sur l'IGN → nouveau lieu 3D."""
    import lieux, webodm
    glb = zip_tmp[:-4] + '.glb'
    try:
        nom = (nom or re.sub(r'[-_ ]*(backup|all|assets)?$', '', os.path.splitext(os.path.basename(nom_fichier))[0], flags=re.I)
               or 'Maquette WebODM').replace('-', ' ').strip()
        ex = webodm.importer(zip_tmp, glb, nom, log=job['lignes'].append, nom_source=os.path.basename(nom_fichier))
        job['lignes'].append("rangement dans les lieux 3D…")
        with open(glb, 'rb') as f:
            l = lieux.ajouter(LIEUX, 'modele.glb', f.read(), nom)
        job.update(lieu=l, ok=True)
    except Exception as e:
        job['lignes'].append("erreur : " + str(e)[:300])
    finally:
        for f in (zip_tmp, glb):
            try:
                os.remove(f)
            except OSError:
                pass
        job['fini'] = True


# ---------------------------------------------------------------- vidéo 4 vues
EXT_VIDEO = ('.mp4', '.mov', '.m4v', '.mkv', '.avi', '.mts')


def dossier_montage(slug, *sous):
    if not re.match(r'^[\w\-]+$', slug or '') or not os.path.isdir(os.path.join(ANALYSES, slug)):
        raise ValueError("analyse inconnue")
    d = os.path.join(ANALYSES, slug, 'montage', *sous)
    os.makedirs(d, exist_ok=True)
    return d


def calage_journal(job, slug, sim, lat, lon, reel):
    """journal de vol (KML) + vol simulé → décalage et vitesse de la vidéo réelle ; JSON pour montage_4 --journal."""
    import journal_vol
    from montage_4 import duree_video
    kml = os.path.join(ANALYSES, slug, 'montage', '_source', 'journal.kml')
    if not os.path.exists(kml):
        return None
    try:
        J = journal_vol.lire_kml(open(kml, encoding='utf-8', errors='replace').read())
        try:
            dv = duree_video(reel)
        except BaseException:
            dv = None
        r = None
        for s_, la, lo, quoi in sims_candidats(slug, sim, lat, lon):
            q = journal_vol.caler(J, s_, la, lo, dv, log=lambda *a: None)
            if q and (r is None or q['cout'] < r['cout']):
                r = q; r['trace'] = quoi
        if r:
            pv = r['video']
            job['lignes'].append(f"journal : passage filmé à {int(pv['debut'] // 60):02d}:{int(pv['debut'] % 60):02d} ({pv['duree']:.0f} s), "
                                 f"écart {r['ecart_m']:.1f} m avec la {r['trace']}")
        if not r or r['ecart_m'] > 25:
            job['lignes'].append("journal de vol : aucun passage filmé ne suit la mission (placement différent ?) → synchro par l'image seule")
            return None
        r.pop('cout', None); r['couverture'] = float(r['couverture'])
        dest = os.path.join(ANALYSES, slug, 'montage', '_source', 'journal_calage.json')
        json.dump(r, open(dest, 'w', encoding='utf-8'), ensure_ascii=False)
        return dest
    except Exception as e:
        job['lignes'].append(f"journal de vol illisible ({str(e)[:120]}) → synchro par l'image seule")
        return None


VOLS = os.path.join(ANALYSES, '_vols')


def sim_analyse(slug):
    """Vol simulé de la mission telle que placée sur la carte (placement.json) → (sim, lat, lon) ou None."""
    pl = os.path.join(ANALYSES, slug, 'placement.json')
    if not os.path.exists(pl):
        return None
    p = json.load(open(pl, encoding='utf-8'))
    if p.get('lat') is None or p.get('lon') is None:
        return None
    q = dict(slug=slug, lat=p['lat'], lon=p['lon'], echelle=p.get('echelle', 1), cap=p.get('cap', 0),
             inclinaison=p.get('inclinaison', 0), devers=p.get('devers', 0), hauteur=p.get('hauteur', 0),
             altmin=p.get('altmin', 2), temps=1, simulation=True)
    return mission_optimisee(q)['sim'], float(p['lat']), float(p['lon'])


def memoriser_export(q):
    """la mission téléchargée (CSV Litchi) est celle qui sera volée : on garde son vol simulé (5 dernières)."""
    slug = os.path.basename(str(q.get('slug', '')))
    r = mission_optimisee(dict(q, slug=slug, simulation=True, temps=1))
    f = os.path.join(ANALYSES, slug, 'missions_exportees.json')
    L = json.load(open(f, encoding='utf-8')) if os.path.exists(f) else []
    L.insert(0, dict(date=time.strftime('%d/%m/%Y %H:%M'), lat=float(q['lat']), lon=float(q['lon']),
                     sim=dict(P=r['sim']['P'], dt=r['sim']['dt']), waypoints=r['waypoints']))
    json.dump(L[:5], open(f, 'w', encoding='utf-8'))
    return dict(ok=True, exports=len(L[:5]))


def sims_candidats(slug, sim=None, lat=None, lon=None):
    """Tracés à comparer au journal de vol : missions exportées (celles qui ont volé), puis placement actuel."""
    out = []
    f = os.path.join(ANALYSES, slug, 'missions_exportees.json')
    if os.path.exists(f):
        for m in json.load(open(f, encoding='utf-8')):
            out.append((m['sim'], m['lat'], m['lon'], f"mission exportée le {m['date']}"))
    if sim and lat is not None:
        out.append((sim, float(lat), float(lon), "placement actuel"))
    else:
        try:
            s_, la, lo = sim_analyse(slug); out.append((s_, la, lo, "placement actuel"))
        except Exception:
            pass
    return out


def nom_analyse(slug):
    mp = os.path.join(ANALYSES, slug, 'viewer', 'data', 'meta.json')
    try:
        return json.load(open(mp, encoding='utf-8')).get('name') or slug
    except Exception:
        return slug


def associer_vol(job, vol):
    """Tâche de fond : quels extraits ce vol a-t-il reproduits ? (reconnaissance par le tracé seulement ; les vidéos
    sont rangées à part par attribuer_videos, sans rien recalculer.) Écart ≤ 8 m avec une mission → l'extrait reçoit le journal."""
    import journal_vol as JV
    try:
        d = os.path.join(VOLS, vol)
        nom_vol = open(os.path.join(d, 'nom.txt'), encoding='utf-8').read()
        texte = open(os.path.join(d, 'vol.kml'), encoding='utf-8', errors='replace').read()
        J = JV.lire_kml(texte)
        job['lignes'].append(f"{len(J['videos'])} passage(s) filmé(s) dans le journal")
        lat_v, lon_v = float(np.median(J['lat'])), float(np.median(J['lon']))
        cands = []
        for slug in sorted(os.listdir(ANALYSES)):
            if slug.startswith('_') or not os.path.isdir(os.path.join(ANALYSES, slug)):
                continue
            pl = os.path.join(ANALYSES, slug, 'placement.json')
            if not os.path.exists(pl):
                continue
            p = json.load(open(pl, encoding='utf-8'))
            if p.get('lat') is None:
                continue
            dist = math.hypot((float(p['lat']) - lat_v) * 111320, (float(p['lon']) - lon_v) * 111320 * math.cos(math.radians(lat_v)))
            if dist > 600:
                continue
            job['lignes'].append(f"comparaison avec « {nom_analyse(slug)} »…")
            for sim, la, lo, quoi in sims_candidats(slug):
                for r in JV.caler_tous(J, sim, la, lo, None, log=lambda *a: None):
                    if r['ecart_m'] <= 8 and r['couverture'] >= 0.7:
                        r['trace'] = quoi; cands.append((r['ecart_m'], r['passage'], slug, r))
        assoc, pris_p, pris_s = [], set(), set()
        mm = lambda x: f"{int(x // 60):02d}:{int(x % 60):02d}"
        for e, k, slug, r in sorted(cands, key=lambda c: c[0]):
            if k in pris_p or slug in pris_s:
                continue
            pris_p.add(k); pris_s.add(slug)
            src = os.path.join(ANALYSES, slug, 'montage', '_source'); os.makedirs(src, exist_ok=True)
            open(os.path.join(src, 'journal.kml'), 'w', encoding='utf-8').write(texte)
            open(os.path.join(src, 'journal.nom'), 'w', encoding='utf-8').write(nom_vol)
            img = os.path.join(ANALYSES, slug, 'montage', '_images', 'temps.json')
            a = dict(slug=slug, nom=nom_analyse(slug), k=k, passage=r['video'], ecart_m=r['ecart_m'], trace=r.get('trace'),
                     video=None, deja_filme=os.path.exists(img))
            json.dump(dict(vol=nom_vol, vol_id=vol, **a), open(os.path.join(src, 'lien.json'), 'w', encoding='utf-8'), ensure_ascii=False)
            assoc.append(a)
            job['lignes'].append(f"passage {mm(r['video']['debut'])} ({r['video']['duree']:.0f} s) → « {a['nom']} », écart {e:.1f} m")
        json.dump(dict(vol=nom_vol, associations=assoc), open(os.path.join(d, 'association.json'), 'w', encoding='utf-8'), ensure_ascii=False)
        job['associations'] = assoc
        attribuer_videos(vol, job['lignes'].append)
        job['ok'] = True
        if not assoc:
            job['lignes'].append("aucun extrait analysé ne correspond à ce vol (missions placées ailleurs, ou trop différentes)")
    except Exception as e:
        job['lignes'].append("erreur : " + str(e)[:300])
    finally:
        job['fini'] = True


def _num_dji(f):
    m = re.search(r'DJI_(\d{3,5})', f, re.I)
    return int(m.group(1)) if m else None


def attribuer_videos(vol, log=lambda *a: None):
    """range chaque vidéo du vol sur un passage filmé, sans toucher aux autres. Choix manuels gardés ; sinon, dans
    l'ordre : heure du nom de fichier (± 2 min) et durée (± 4 s) ; durée seule si elle ne désigne qu'un passage libre ;
    numéros DJI_0427, 0428… dans l'ordre des passages reconnus. Puis relie la vidéo à l'extrait du passage (vol_reel).
    Renvoie les extraits dont la vidéo a changé."""
    import journal_vol as JV
    from montage_4 import duree_video
    d = os.path.join(VOLS, vol); dv = os.path.join(d, 'videos'); os.makedirs(dv, exist_ok=True)
    fj = os.path.join(d, 'videos.json')
    V = json.load(open(fj, encoding='utf-8')) if os.path.exists(fj) else {}
    for f in list(V):
        if not os.path.exists(os.path.join(dv, f)):
            del V[f]
    for f in sorted(os.listdir(dv)):
        if f not in V:
            try:
                du = duree_video(os.path.join(dv, f))
            except BaseException:
                du = None
            V[f] = dict(duree=round(du, 1) if du else None, passage=None, manuel=False)
    nom_vol = open(os.path.join(d, 'nom.txt'), encoding='utf-8').read()
    J = JV.lire_kml(open(os.path.join(d, 'vol.kml'), encoding='utf-8', errors='replace').read())
    P = J['videos']
    ass = json.load(open(os.path.join(d, 'association.json'), encoding='utf-8')).get('associations', []) if os.path.exists(os.path.join(d, 'association.json')) else []
    par_k = {a['k']: a for a in ass if 'k' in a}
    for f, v in V.items():                                  # le choix automatique est refait, le manuel gardé
        if not v['manuel']:
            v['passage'] = None
    pris = {v['passage'] for v in V.values() if v['passage'] is not None}
    libres = lambda: [f for f, v in V.items() if v['passage'] is None and not v['manuel']]
    dep = JV.heure_depart(nom_vol)
    for f in libres():                                      # 1. heure du nom + durée
        hv, du = JV.heure_video(f), V[f]['duree']
        if dep and hv and du:
            c = [(abs((hv - dep).total_seconds() - p['debut']), k) for k, p in enumerate(P)
                 if k not in pris and abs(du - p['duree']) <= 4 and abs((hv - dep).total_seconds() - p['debut']) <= 120]
            if c:
                k = min(c)[1]; V[f]['passage'] = k; pris.add(k)
    for f in libres():                                      # 2. durée seule, si un seul passage libre colle
        du = V[f]['duree']
        if du:
            c = [k for k, p in enumerate(P) if k not in pris and abs(du - p['duree']) <= 4]
            if len(c) == 1:
                V[f]['passage'] = c[0]; pris.add(c[0])
    rest = sorted([f for f in libres() if _num_dji(f) is not None], key=_num_dji)     # 3. ordre des numéros DJI
    kk = sorted(k for k in par_k if k not in pris)
    if rest and len(rest) == len(kk):
        for f, k in zip(rest, kk):
            V[f]['passage'] = k; pris.add(k)
    json.dump(V, open(fj, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    mm = lambda x: f"{int(x // 60):02d}:{int(x % 60):02d}"
    changes = []
    for k, a in par_k.items():                              # vidéo retirée ou déplacée : l'extrait la perd
        src = os.path.join(ANALYSES, a['slug'], 'montage', '_source'); orig = os.path.join(src, 'vol_reel.origine')
        if os.path.exists(orig):
            o = open(orig, encoding='utf-8').read()
            if o.startswith(vol + '/') and V.get(o.split('/', 1)[1], {}).get('passage') != k:
                for x in os.listdir(src):
                    if x.startswith('vol_reel'):
                        os.remove(os.path.join(src, x))
    for f, v in V.items():
        a = par_k.get(v['passage'])
        if not a:
            continue
        src = os.path.join(ANALYSES, a['slug'], 'montage', '_source'); os.makedirs(src, exist_ok=True)
        orig = os.path.join(src, 'vol_reel.origine'); cle = f"{vol}/{f}"
        if os.path.exists(orig) and open(orig, encoding='utf-8').read() == cle and any(x.startswith('vol_reel.') and not x.endswith('.origine') for x in os.listdir(src)):
            continue
        for x in os.listdir(src):
            if x.startswith('vol_reel') and not x.endswith('.origine'):
                os.remove(os.path.join(src, x))
        dest = os.path.join(src, 'vol_reel' + os.path.splitext(f)[1].lower())
        try:
            os.link(os.path.join(dv, f), dest)                 # même disque : pas de copie
        except OSError:
            shutil.copy2(os.path.join(dv, f), dest)
        open(orig, 'w', encoding='utf-8').write(cle)
        lp = os.path.join(src, 'lien.json')
        if os.path.exists(lp):
            L = json.load(open(lp, encoding='utf-8')); L['video'] = f
            json.dump(L, open(lp, 'w', encoding='utf-8'), ensure_ascii=False)
        changes.append(a['slug'])
        log(f"vidéo « {f} » → passage {mm(P[v['passage']]['debut'])} → « {a['nom']} »")
    return changes


def ranger_et_monter(vol):
    """Après l'ajout ou le déplacement d'une vidéo : rangement, puis remontage en tâche de fond des extraits concernés."""
    lignes = []
    changes = attribuer_videos(vol, lignes.append)
    jid = None
    if changes:
        jid = uuid.uuid4().hex[:8]; JOBS[jid] = dict(lignes=list(lignes), fini=False, ok=False)
        def f(job=JOBS[jid]):
            try:
                remonter_lot(changes, job['lignes'].append); job['ok'] = True
            finally:
                job['fini'] = True
        threading.Thread(target=f, daemon=True).start()
    return dict(ok=True, lignes=lignes, job=jid, changes=changes)


def migrer_vols():
    """anciens dossiers de vol (un par fichier KML) regroupés en un dossier par heure de départ, vidéos comprises,
    puis reconnaissance refaite pour connaître le numéro de chaque passage."""
    import journal_vol as JV
    if not os.path.isdir(VOLS):
        return
    refaire = set()
    for v in os.listdir(VOLS):
        d = os.path.join(VOLS, v)
        if v.startswith('vol_') or not os.path.exists(os.path.join(d, 'vol.kml')):
            continue
        try:
            nom = open(os.path.join(d, 'nom.txt'), encoding='utf-8').read()
            nv, _ = creer_vol(open(os.path.join(d, 'vol.kml'), encoding='utf-8', errors='replace').read(), nom)
            for f in os.listdir(os.path.join(d, 'videos')) if os.path.isdir(os.path.join(d, 'videos')) else []:
                dest = os.path.join(VOLS, nv, 'videos', f)
                if not os.path.exists(dest):
                    deplacer(os.path.join(d, 'videos', f), dest)
            shutil.rmtree(d, ignore_errors=True); refaire.add(nv)
        except Exception as e:
            print("vol non migré :", v, e)
    for nv in sorted(refaire):
        job = dict(lignes=[], fini=False, ok=False, associations=[])
        associer_vol(job, nv)
        print(f"vol {nv} : " + " ; ".join(job['lignes'][-4:]))


def remonter_lot(slugs, note=lambda *a: None):
    """Remonte, l'un après l'autre, les extraits déjà filmés dont la vidéo du drone a changé (sans navigateur)."""
    for sl in slugs:
        if not os.path.exists(os.path.join(ANALYSES, sl, 'montage', '_images', 'temps.json')):
            note(f"« {nom_analyse(sl)} » : vidéo du drone prête ; clique « Créer la vidéo » pour filmer la carte"); continue
        note(f"« {nom_analyse(sl)} » : montage…")
        j2 = dict(lignes=[], fini=False, ok=False, fichiers=[])
        lancer_montage(j2, sl, None)
        note(f"« {nom_analyse(sl)} » : vidéos 4 vues prêtes ✓" if j2['ok'] else f"« {nom_analyse(sl)} » : échec du montage ({(j2['lignes'] or ['?'])[-1][:80]})")


def film_present(slug):
    mp = os.path.join(ANALYSES, slug, 'viewer', 'data', 'meta.json')
    m = json.load(open(mp, encoding='utf-8')) if os.path.exists(mp) else {}
    return bool(m.get('video_file')) and os.path.exists(os.path.join(ANALYSES, slug, 'viewer', 'data', m['video_file']))


def recharger_film(job, slug, url=None, fichier=None):
    """recrée viewer/data/extrait.mp4 d'une analyse (film supprimé ou jamais copié), depuis un lien ou un fichier.
    Un fichier qui a la durée de l'extrait est pris tel quel ; sinon on y coupe [début, fin] de l'analyse."""
    try:
        d = os.path.join(ANALYSES, slug); vd = os.path.join(d, 'viewer', 'data')
        src = json.load(open(os.path.join(d, 'source.json'), encoding='utf-8')) if os.path.exists(os.path.join(d, 'source.json')) else {}
        meta = json.load(open(os.path.join(vd, 'meta.json'), encoding='utf-8'))
        debut = float(src.get('debut', meta.get('video_start', 0) or 0))
        fin = float(src.get('fin') or meta.get('video_end') or 0)
        if not fin:
            raise RuntimeError("bornes de l'extrait inconnues (source.json absent)")
        if url:
            fichier, _ = telecharger_extrait(job, url, debut, fin)
        if not fichier or not os.path.exists(fichier):
            raise RuntimeError("vidéo introuvable")
        from montage_4 import duree_video
        du = duree_video(fichier)
        deja = abs(du - (fin - debut)) <= 1.5
        if not deja and du < fin - 0.5:
            raise RuntimeError(f"cette vidéo dure {mmss(du)} : elle ne contient pas l'extrait {mmss(debut)}–{mmss(fin)}")
        job['lignes'].append("vidéo prise telle quelle (c'est l'extrait)" if deja else f"découpe de {mmss(debut)} à {mmss(fin)}…")
        cmd = [ffmpeg(), '-v', 'error', '-y'] + ([] if deja else ['-ss', f'{debut:.3f}']) + ['-i', fichier, '-t', f'{fin - debut:.3f}',
               '-vf', 'scale=960:-2', '-an', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '27', '-pix_fmt', 'yuv420p',
               '-movflags', '+faststart', os.path.join(vd, 'extrait.mp4')]
        subprocess.run(cmd, check=True, capture_output=True)
        meta['video_file'] = 'extrait.mp4'; meta.setdefault('video_offset', 0)
        json.dump(meta, open(os.path.join(vd, 'meta.json'), 'w', encoding='utf-8'), ensure_ascii=False)
        job['lignes'].append("film d'origine rechargé ✓"); job['ok'] = True
    except subprocess.CalledProcessError as e:
        job['lignes'].append("erreur : découpe impossible (" + (e.stderr or b'').decode('utf-8', 'replace')[-200:] + ")")
    except Exception as e:
        job['lignes'].append("erreur : " + str(e)[:300])
    finally:
        job['fini'] = True


def etat_postprod():
    """pour chaque extrait placé ou monté : journal lié, vidéo du drone, images filmées, vidéos 4 vues."""
    out = []
    for a in liste_analyses():
        m = os.path.join(ANALYSES, a['slug'], 'montage'); src = os.path.join(m, '_source')
        if not (a['place'] or os.path.isdir(m)):
            continue
        lien = os.path.join(src, 'lien.json'); syn = os.path.join(m, 'synchro.json')
        travaille = os.path.exists(lien) or os.path.exists(os.path.join(src, 'journal.kml')) or os.path.exists(os.path.join(m, '_images', 'temps.json')) \
            or (os.path.isdir(src) and any(f.startswith('vol_reel') for f in os.listdir(src))) \
            or (os.path.isdir(m) and any(f.endswith('.mp4') for f in os.listdir(m)))
        if not travaille:
            continue
        fich = sorted(f for f in os.listdir(m) if f.endswith('.mp4') and not f.endswith('.part.mp4')) if os.path.isdir(m) else []
        srcj = os.path.join(ANALYSES, a['slug'], 'source.json')
        sj = json.load(open(srcj, encoding='utf-8')) if os.path.exists(srcj) else {}
        out.append(dict(slug=a['slug'], nom=a['nom'], place=a['place'], film=film_present(a['slug']),
                        source=dict(url=sj.get('url') or '', debut=sj.get('debut'), fin=sj.get('fin')),
                        exports=len(json.load(open(os.path.join(ANALYSES, a['slug'], 'missions_exportees.json'), encoding='utf-8')))
                        if os.path.exists(os.path.join(ANALYSES, a['slug'], 'missions_exportees.json')) else 0,
                        journal=open(os.path.join(src, 'journal.nom'), encoding='utf-8').read() if os.path.exists(os.path.join(src, 'journal.nom')) else None,
                        lien=json.load(open(lien, encoding='utf-8')) if os.path.exists(lien) else None,
                        reel=os.path.isdir(src) and any(f.startswith('vol_reel') and not f.endswith('.origine') for f in os.listdir(src)),
                        filme=os.path.exists(os.path.join(m, '_images', 'temps.json')),
                        synchro=json.load(open(syn, encoding='utf-8')) if os.path.exists(syn) else None,
                        videos=[f"/analyses/{a['slug']}/montage/{f}" for f in fich],
                        date=time.strftime('%d/%m/%Y %H:%M', time.localtime(os.path.getmtime(os.path.join(m, fich[0])))) if fich else None))
    return out


def creer_vol(texte, nom, garder_videos=True):
    """un vol = une heure de départ (les KML « Camera » et « Video Only » du même vol vont ensemble ; on garde le plus
    complet). Les vidéos déjà rangées ne sont jamais effacées. Renvoie (vol, journal_change)."""
    import journal_vol as JV
    dep = JV.heure_depart(nom)
    vol = f"vol_{dep:%Y%m%d_%H%M}" if dep else (slugify(os.path.splitext(nom)[0])[:50] or uuid.uuid4().hex[:8])
    d = os.path.join(VOLS, vol); os.makedirs(os.path.join(d, 'videos'), exist_ok=True)
    k = os.path.join(d, 'vol.kml')
    if os.path.exists(k):
        try:
            ancien = len(JV.lire_kml(open(k, encoding='utf-8', errors='replace').read())['t'])
        except Exception:
            ancien = 0
        if ancien >= len(JV.lire_kml(texte)['t']):
            return vol, False
    open(k, 'w', encoding='utf-8').write(texte)
    open(os.path.join(d, 'nom.txt'), 'w', encoding='utf-8').write(nom)
    return vol, True


# ---------- dossier d'import surveillé (KML + vidéos du drone glissés par l'explorateur)
DOSSIER_IMPORT = os.path.join(DONNEES, 'A_IMPORTER')
IMPORT = dict(lignes=[], a_filmer=[], actif=False)


def note_import(t):
    IMPORT['lignes'].append(time.strftime('%H:%M ') + t); del IMPORT['lignes'][:-60]


def deplacer(src, dest):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest):
        os.remove(dest)
    try:
        os.replace(src, dest)
    except OSError:
        shutil.move(src, dest)


def surveiller_import():
    """Toutes les 5 s : fichiers stables (taille inchangée 2 fois de suite) → KML = nouveau vol ; vidéo = rangée dans le vol dont
    l'heure et la durée d'un passage collent. Après chaque lot : recherche des extraits reproduits, remontage direct des extraits
    déjà filmés, les autres attendent l'accueil (tournage sur la carte)."""
    import journal_vol as JV
    from montage_4 import duree_video
    os.makedirs(DOSSIER_IMPORT, exist_ok=True)
    lis = os.path.join(DOSSIER_IMPORT, 'LISEZMOI.txt')
    if not os.path.exists(lis):
        open(lis, 'w', encoding='utf-8').write("Glisse ici le journal de vol (KML Airdata ou DJI) et les vidéos du drone (DJI_….MP4).\n"
                                              "video2drone les range tout seul (quand il est ouvert), retrouve les extraits reproduits\n"
                                              "et fabrique leurs vidéos 4 vues (module Post-prod de l'accueil).\n")
    vus, attente, a_reconnaitre, a_ranger, calme = {}, {}, set(), set(), 0
    while True:
        time.sleep(5)
        try:
            stables = []
            for f in os.listdir(DOSSIER_IMPORT):
                ch = os.path.join(DOSSIER_IMPORT, f)
                if not os.path.isfile(ch) or f == 'LISEZMOI.txt' or f.startswith(('~', '.')) or f.endswith(('.part', '.crdownload', '.tmp')):
                    continue
                sig = (os.path.getsize(ch), os.path.getmtime(ch))
                if vus.get(f) == sig:
                    stables.append(f)
                vus[f] = sig
            kml = [f for f in stables if f.lower().endswith('.kml')]
            vids = [f for f in stables if os.path.splitext(f)[1].lower() in EXT_VIDEO]
            for f in kml:
                ch = os.path.join(DOSSIER_IMPORT, f)
                try:
                    texte = open(ch, encoding='utf-8', errors='replace').read(); J = JV.lire_kml(texte)
                    vol, change = creer_vol(texte, f)
                    deplacer(ch, os.path.join(VOLS, vol, f))
                    if change:
                        a_reconnaitre.add(vol); note_import(f"tracé de vol « {f} » chargé : {len(J['videos'])} passage(s) filmé(s)")
                    else:
                        note_import(f"« {f} » : ce vol est déjà chargé (tracé gardé)")
                except Exception as e:
                    deplacer(ch, os.path.join(DOSSIER_IMPORT, '_refuses', f)); note_import(f"« {f} » refusé : {str(e)[:100]}")
                vus.pop(f, None)
            for f in vids:
                ch = os.path.join(DOSSIER_IMPORT, f)
                try:
                    du = duree_video(ch)
                except BaseException:
                    continue
                vols = [v for v in sorted(os.listdir(VOLS), key=lambda x: -os.path.getmtime(os.path.join(VOLS, x)))
                        if os.path.exists(os.path.join(VOLS, v, 'vol.kml'))] if os.path.isdir(VOLS) else []
                place = None
                hv = JV.heure_video(f)
                for v in vols:                              # vol dont un passage colle par l'heure du nom de fichier
                    dep = JV.heure_depart(open(os.path.join(VOLS, v, 'nom.txt'), encoding='utf-8').read())
                    if hv and dep and -300 <= (hv - dep).total_seconds() <= 3 * 3600:
                        place = v; break
                if place is None and vols and not hv:       # sans heure dans le nom : le dernier vol chargé
                    place = vols[0]
                if place:
                    deplacer(ch, os.path.join(VOLS, place, 'videos', f)); a_ranger.add(place); vus.pop(f, None)
                    note_import(f"vidéo « {f} » ({du:.0f} s) ajoutée au vol du {nom_vol_court(place)}")
                elif f not in attente:
                    attente[f] = time.time(); note_import(f"vidéo « {f} » en attente : charge d'abord le tracé de vol (KML)")
            if kml or vids:
                calme = 0; IMPORT['actif'] = True
                continue
            calme += 1
            if (a_reconnaitre or a_ranger) and calme >= 2:   # lot terminé (10 s sans nouveau fichier)
                changes = []
                for vol in sorted(a_reconnaitre):           # nouveau tracé : reconnaissance des extraits (une fois)
                    job = dict(lignes=[], fini=False, ok=False, associations=[])
                    associer_vol(job, vol)
                    for l in job['lignes']:
                        if l.startswith(('passage', 'aucun', 'erreur', 'vidéo')):
                            note_import(l)
                    changes += [a['slug'] for a in job.get('associations', [])]
                for vol in sorted(a_ranger - a_reconnaitre):  # nouvelles vidéos seulement : rangées, rien d'autre
                    changes += attribuer_videos(vol, note_import)
                remonter_lot(sorted(set(sl for sl in changes if any(x.startswith('vol_reel') and not x.endswith('.origine')
                                    for x in os.listdir(os.path.join(ANALYSES, sl, 'montage', '_source'))))), note_import)
                a_reconnaitre.clear(); a_ranger.clear(); IMPORT['actif'] = False
        except Exception as e:
            note_import("erreur du dossier d'import : " + str(e)[:120])


def nom_vol_court(vol):
    import journal_vol as JV
    try:
        dep = JV.heure_depart(open(os.path.join(VOLS, vol, 'nom.txt'), encoding='utf-8').read())
    except Exception:
        dep = None
    return f"{dep:%d/%m/%Y à %H:%M}" if dep else vol


def liste_vols():
    out = []
    if not os.path.isdir(VOLS):
        return out
    import journal_vol as JV
    for v in sorted(os.listdir(VOLS)):
        d = os.path.join(VOLS, v)
        if not os.path.exists(os.path.join(d, 'vol.kml')):
            continue
        try:
            JJ = JV.lire_kml(open(os.path.join(d, 'vol.kml'), encoding='utf-8', errors='replace').read())
        except Exception:
            continue
        ass = os.path.join(d, 'association.json'); fj = os.path.join(d, 'videos.json')
        A = json.load(open(ass, encoding='utf-8')).get('associations', []) if os.path.exists(ass) else None
        V = json.load(open(fj, encoding='utf-8')) if os.path.exists(fj) else {}
        par_k = {a['k']: a for a in (A or []) if 'k' in a}
        passages = []
        for k, p in enumerate(JJ['videos']):
            a = par_k.get(k); vids = [f for f, x in V.items() if x.get('passage') == k]
            passages.append(dict(k=k, debut=p['debut'], duree=p['duree'],
                                 extrait=dict(slug=a['slug'], nom=a['nom'], ecart_m=a['ecart_m']) if a else None, videos=vids))
        out.append(dict(vol=v, titre=nom_vol_court(v),
                        nom=open(os.path.join(d, 'nom.txt'), encoding='utf-8').read() if os.path.exists(os.path.join(d, 'nom.txt')) else v,
                        passages=passages, reconnu=A is not None,
                        videos=[dict(fichier=f, duree=x.get('duree'), passage=x.get('passage'), manuel=x.get('manuel', False))
                                for f, x in sorted(V.items())],
                        t=os.path.getmtime(os.path.join(d, 'vol.kml'))))
    return sorted(out, key=lambda x: x['t'], reverse=True)


VERROUS = {}


def reinitialiser_postprod():
    """remet la post-prod à zéro sans rien effacer : montages des extraits, vols chargés et vidéos du drone
    partent dans analyses/_corbeille/postprod_<date>/ (les analyses, placements et missions exportées restent)."""
    if any(v.locked() for v in VERROUS.values()):
        return {'erreur': "un montage est en cours : attends qu'il finisse"}
    dest = os.path.join(ANALYSES, '_corbeille', 'postprod_' + time.strftime('%Y%m%d_%H%M%S'))
    vid = os.path.join(dest, 'videos_du_drone'); n_ext = n_vol = n_vid = 0
    for a in os.listdir(ANALYSES):
        m = os.path.join(ANALYSES, a, 'montage')
        if not a.startswith('_') and os.path.isdir(m):
            os.makedirs(os.path.join(dest, 'montages'), exist_ok=True)
            shutil.move(m, os.path.join(dest, 'montages', a)); n_ext += 1
    if os.path.isdir(VOLS):
        for f in os.listdir(VOLS):
            ch = os.path.join(VOLS, f)
            if f == 'LISEZMOI.txt':
                continue
            if os.path.isdir(ch):
                vd = os.path.join(ch, 'videos')
                for v in (os.listdir(vd) if os.path.isdir(vd) else []):      # vidéos à part : faciles à recharger
                    os.makedirs(vid, exist_ok=True); shutil.move(os.path.join(vd, v), os.path.join(vid, v)); n_vid += 1
                os.makedirs(os.path.join(dest, 'vols'), exist_ok=True)
                shutil.move(ch, os.path.join(dest, 'vols', f)); n_vol += 1
            elif f.lower().endswith('.kml'):
                os.makedirs(os.path.join(dest, 'kml'), exist_ok=True); shutil.move(ch, os.path.join(dest, 'kml', f))
    IMPORT['a_filmer'].clear()
    return {'ok': True, 'dossier': dest, 'videos': vid if n_vid else dest, 'extraits': n_ext, 'vols': n_vol, 'nb_videos': n_vid}



def lancer_montage(job, slug, decalage, sim=None, lat=None, lon=None):
    """un seul montage à la fois par extrait (les autres attendent leur tour)."""
    v = VERROUS.setdefault(slug, threading.Lock())
    if v.locked():
        job['lignes'].append("un montage de cet extrait est déjà en cours : celui-ci attend son tour…")
    with v:
        _lancer_montage(job, slug, decalage, sim, lat, lon)


def _lancer_montage(job, slug, decalage, sim=None, lat=None, lon=None):
    """Tâche de fond : moteur/montage_4.py sur les vues filmées par la page Carte et la vidéo du vol réel."""
    try:
        src = dossier_montage(slug, '_source')
        reels = [f for f in os.listdir(src) if f.startswith('vol_reel') and not f.endswith('.origine')]
        if not reels:
            job['lignes'].append("pas de vidéo du vol réel : la vidéo sera faite avec un panneau « pas de vidéo »")
        img = dossier_montage(slug, '_images')
        cmd = cmd_moteur('montage_4.py', os.path.join(ANALYSES, slug), '--images', img, '--pas-ouvrir') + \
            (['--reel', os.path.join(src, reels[0])] if reels else [])
        if decalage is not None:
            cmd += ['--decalage-reel', f'{float(decalage):.3f}']
        else:
            jc = calage_journal(job, slug, sim, lat, lon, os.path.join(src, reels[0])) if reels else None
            if jc:
                cmd += ['--journal', jc]
        env = dict(os.environ, PYTHONIOENCODING='utf-8')
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8',
                             errors='replace', cwd=MOTEUR, env=env)
        for ligne in p.stdout:
            ligne = ligne.rstrip()
            if ligne:
                job['lignes'].append(ligne[:400]); del job['lignes'][:-200]
        p.wait()
        if p.returncode != 0:
            raise RuntimeError(job['lignes'][-1] if job['lignes'] else "montage interrompu")
        syn = json.load(open(os.path.join(ANALYSES, slug, 'montage', 'synchro.json'), encoding='utf-8'))
        job['fichiers'] = [f"/analyses/{slug}/montage/{f}" for f in syn.get('fichiers', [])]
        job['synchro'] = syn; job['ok'] = True
        # images gardées après réussite pour « Refaire le montage seul » (ex. autre seconde de départ) ;
        # remplacées au prochain tournage de cet extrait.
    except Exception as e:
        job['lignes'].append("erreur : " + str(e)[:300])
    finally:
        job['fini'] = True


LIENS_CARTE = '<script src="/web/carte_liens.js" defer></script>'
THEME = (f'<link rel="stylesheet" href="/web/theme.css?v={VERSION}">'
         '<link rel="icon" type="image/svg+xml" href="/web/icone.svg">')


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=ICI, **k)

    def log_message(self, *a):
        pass

    def translate_path(self, path):
        """/analyses/… dans le dossier des données, le reste (pages, bibliothèques) dans celui du code."""
        p = unquote(urlparse(path).path)
        base = os.path.realpath(DONNEES if p.startswith('/analyses/') else ICI)
        full = os.path.realpath(os.path.join(base, *[x for x in p.split('/') if x not in ('', '.', '..')]))
        return full if full == base or full.startswith(base + os.sep) else os.path.join(base, '__')

    def _json(self, obj, code=200):
        b = json.dumps(obj, ensure_ascii=False).encode('utf-8')
        self.send_response(code); self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)

    def _page(self, rel, liens=False):
        """Page HTML du dossier web/ ; avec liens=True, ajoute le script des boutons « Carte »."""
        t = open(os.path.join(ICI, 'web', rel), encoding='utf-8').read()
        k = t.lower().find('</head>')
        if k >= 0:
            t = t[:k] + THEME + t[k:]
        if liens and os.path.exists(os.path.join(ICI, 'web', 'carte_liens.js')):
            k = t.lower().rfind('</body>')
            t = t[:k] + LIENS_CARTE + t[k:] if k >= 0 else t + LIENS_CARTE
        b = t.encode('utf-8')
        self.send_response(200); self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Cache-Control', 'no-cache')
        self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)

    def _video(self, chemin):
        """Envoi par morceaux (en-tête Range) : nécessaire pour avancer dans la vidéo."""
        taille = os.path.getsize(chemin); deb, fin = 0, taille - 1
        rg = re.match(r'bytes=(\d*)-(\d*)', self.headers.get('Range', ''))
        if rg:
            if rg.group(1):
                deb = int(rg.group(1)); fin = int(rg.group(2)) if rg.group(2) else taille - 1
            else:
                deb = max(0, taille - int(rg.group(2)))
            fin = min(fin, taille - 1)
            self.send_response(206); self.send_header('Content-Range', f'bytes {deb}-{fin}/{taille}')
        else:
            self.send_response(200)
        self.send_header('Content-Type', 'video/mp4' if chemin.endswith('.mp4') else 'video/webm')
        self.send_header('Accept-Ranges', 'bytes'); self.send_header('Content-Length', str(fin - deb + 1)); self.end_headers()
        with open(chemin, 'rb') as f:
            f.seek(deb); reste = fin - deb + 1
            while reste > 0:
                blk = f.read(min(reste, 1 << 20))
                if not blk:
                    break
                try:
                    self.wfile.write(blk)
                except (BrokenPipeError, ConnectionResetError):
                    return
                reste -= len(blk)

    def do_GET(self):
        u = urlparse(self.path)
        chemin = self.translate_path(self.path)
        if u.path.startswith('/analyses/') and chemin.startswith(ANALYSES) and chemin.endswith(('.mp4', '.webm')) and os.path.isfile(chemin):
            return self._video(chemin)
        if re.match(r'^/analyses/[^/]+/viewer/(index\.html)?$', u.path):
            return self._page('visionneuse.html', liens=True)   # une seule visionneuse pour toutes les analyses
        if re.match(r'^/analyses/[^/]+/carte/(index\.html)?$', u.path):
            return self._page('carte.html')                      # une seule page carte
        if u.path in ('/', '/index.html'):
            return self._page('accueil.html', liens=True)
        elif u.path == '/api/liste':
            return self._json(liste_analyses())
        elif u.path == '/api/infos':
            try:
                return self._json(infos_lien(parse_qs(u.query).get('url', [''])[0]))
            except Exception as e:
                return self._json({'erreur': str(e)[:200]}, 400)
        elif u.path == '/api/placement':
            try:
                return self._json(placement(parse_qs(u.query).get('slug', [''])[0]))
            except Exception as e:
                return self._json({'erreur': str(e)[:200]}, 404)
        elif u.path == '/api/tuile':
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                data, typ = tuile(q.get('f', ''), q.get('z', -1), q.get('x', -1), q.get('y', -1))
            except Exception as e:
                return self._json({'erreur': str(e)[:200]}, 404)
            self.send_response(200); self.send_header('Content-Type', typ); self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'max-age=604800'); self.end_headers(); self.wfile.write(data)
            return
        elif u.path == '/api/relief/vue':
            try:
                import relief_vue
                slug = os.path.basename(parse_qs(u.query).get('slug', [''])[0])
                return self._json(relief_vue.decor(os.path.join(ANALYSES, slug)))
            except Exception as e:
                return self._json({'ok': False, 'raison': str(e)[:200]})
        elif u.path == '/api/version':
            return self._json({'version': VERSION, 'donnees': DONNEES})
        elif u.path == '/api/relief':
            try:
                return self._json(relief_analyse(parse_qs(u.query).get('slug', [''])[0]))
            except Exception as e:
                return self._json({'erreur': str(e)[:200]}, 404)
        elif u.path == '/api/lidar/octets':
            try:
                data, a, b = octets_lidar(parse_qs(u.query).get('u', [''])[0], self.headers.get('Range'))
            except Exception as e:
                return self._json({'erreur': str(e)[:200]}, 502)
            self.send_response(206); self.send_header('Content-Type', 'application/octet-stream')
            self.send_header('Content-Range', f'bytes {a}-{b}/*'); self.send_header('Content-Length', str(len(data)))
            self.end_headers(); self.wfile.write(data)
            return
        elif u.path == '/api/lieux':                         # lieux 3D
            import lieux
            return self._json(lieux.lister(LIEUX))
        elif u.path == '/api/import':                       # dossier d'import surveillé
            return self._json(dict(IMPORT, dossier=DOSSIER_IMPORT))
        elif u.path == '/api/postprod':                     # module Post-prod de l'accueil
            return self._json(etat_postprod())
        elif u.path == '/api/vols':
            return self._json(liste_vols())
        elif u.path == '/api/montage/journal':              # journal de vol déjà importé pour cet extrait
            try:
                import journal_vol
                d = dossier_montage(parse_qs(u.query).get('slug', [''])[0], '_source')
                k = os.path.join(d, 'journal.kml')
                if not os.path.exists(k):
                    return self._json({'journal': None, 'reel': any(f.startswith('vol_reel') and not f.endswith('.origine') for f in os.listdir(d))})
                nom = open(os.path.join(d, 'journal.nom'), encoding='utf-8').read() if os.path.exists(os.path.join(d, 'journal.nom')) else 'journal.kml'
                lien = os.path.join(d, 'lien.json')
                return self._json({'journal': nom, 'lien': json.load(open(lien, encoding='utf-8')) if os.path.exists(lien) else None,
                                   'reel': any(f.startswith('vol_reel') and not f.endswith('.origine') for f in os.listdir(d)),
                                   **journal_vol.resume(journal_vol.lire_kml(open(k, encoding='utf-8', errors='replace').read()))})
            except Exception as e:
                return self._json({'erreur': str(e)[:200]}, 400)
        elif u.path == '/api/etat':
            j = JOBS.get(parse_qs(u.query).get('job', [''])[0])
            return self._json(j or {'erreur': 'inconnu'}, 200 if j else 404)
        elif not (u.path.startswith('/web/') or u.path.startswith('/analyses/')):
            return self.send_error(404)
        return super().do_GET()

    def do_POST(self):
        u = urlparse(self.path)
        n = int(self.headers.get('Content-Length', 0))
        if u.path == '/api/upload':
            nom = os.path.basename(unquote(parse_qs(u.query).get('nom', ['video.mp4'])[0]))
            dest = os.path.join(VIDEOS, re.sub(r'[^\w.\- ]', '_', nom))
            with open(dest, 'wb') as f:
                while n > 0:
                    blk = self.rfile.read(min(n, 1 << 20))
                    if not blk:
                        break
                    f.write(blk); n -= len(blk)
            return self._json({'video': dest})
        if u.path == '/api/lieux/webodm':                   # export WebODM (zip) converti en lieu 3D, en tâche de fond
            q = parse_qs(u.query)
            if n <= 0 or n > (16 << 30):
                return self._json({'erreur': "zip vide ou trop gros (16 Go maximum)"}, 400)
            dossier = os.path.join(LIEUX, '_import')
            os.makedirs(dossier, exist_ok=True)
            jid = uuid.uuid4().hex[:8]
            dest = os.path.join(dossier, jid + '.zip')
            with open(dest, 'wb') as f:
                reste = n
                while reste > 0:
                    blk = self.rfile.read(min(reste, 1 << 22))
                    if not blk:
                        break
                    f.write(blk); reste -= len(blk)
            JOBS[jid] = dict(lignes=[], fini=False, ok=False, lieu=None)
            threading.Thread(target=importer_webodm, args=(JOBS[jid], dest, q.get('fichier', [''])[0], q.get('nom', [''])[0]),
                             daemon=True).start()
            return self._json({'job': jid})
        if u.path == '/api/film/fichier':                   # film d'origine rechargé depuis un fichier, corps brut
            q = parse_qs(u.query)
            slug = os.path.basename(q.get('slug', [''])[0]); nom = os.path.basename(q.get('fichier', ['film.mp4'])[0])
            if not os.path.isdir(os.path.join(ANALYSES, slug)) or n <= 0:
                return self._json({'erreur': "analyse inconnue ou fichier vide"}, 400)
            dest = os.path.join(VIDEOS, re.sub(r'[^\w.\- ]', '_', nom))
            with open(dest, 'wb') as f:
                reste = n
                while reste > 0:
                    blk = self.rfile.read(min(reste, 1 << 22))
                    if not blk:
                        break
                    f.write(blk); reste -= len(blk)
            jid = uuid.uuid4().hex[:8]; JOBS[jid] = dict(lignes=["vidéo reçue…"], fini=False, ok=False)
            threading.Thread(target=recharger_film, args=(JOBS[jid], slug, None, dest), daemon=True).start()
            return self._json({'job': jid})
        if u.path in ('/api/vol/kml', '/api/vol/video'):    # vol réel importé depuis l'accueil, corps brut
            q = parse_qs(u.query)
            nom = os.path.basename(q.get('fichier', [''])[0]) or 'vol.kml'
            if u.path == '/api/vol/kml':
                if n <= 0 or n > (64 << 20):
                    return self._json({'erreur': "fichier vide ou trop gros"}, 400)
                texte = self.rfile.read(n).decode('utf-8', errors='replace')
                try:
                    import journal_vol
                    J = journal_vol.lire_kml(texte)
                except ValueError as e:
                    return self._json({'erreur': str(e)}, 400)
                vol, change = creer_vol(texte, nom)
                jid = None
                if change or not os.path.exists(os.path.join(VOLS, vol, 'association.json')):
                    jid = uuid.uuid4().hex[:8]
                    JOBS[jid] = dict(lignes=["recherche des extraits reproduits pendant ce vol…"], fini=False, ok=False, associations=[])
                    threading.Thread(target=associer_vol, args=(JOBS[jid], vol), daemon=True).start()
                return self._json({'vol': vol, 'job': jid, 'deja': not change, 'journal': nom, **journal_vol.resume(J)})
            vol = os.path.basename(q.get('vol', [''])[0])
            ext = os.path.splitext(nom)[1].lower()
            if not vol or not os.path.isdir(os.path.join(VOLS, vol)) or ext not in EXT_VIDEO:
                return self._json({'erreur': "vidéo refusée (format ou vol inconnu)"}, 400)
            dv = os.path.join(VOLS, vol, 'videos'); os.makedirs(dv, exist_ok=True)
            with open(os.path.join(dv, re.sub(r'[^\w.\- ]', '_', nom)), 'wb') as f:
                reste = n
                while reste > 0:
                    blk = self.rfile.read(min(reste, 1 << 22))
                    if not blk:
                        break
                    f.write(blk); reste -= len(blk)
            return self._json(ranger_et_monter(vol))
        if u.path == '/api/montage/journal':                # journal de vol (KML Airdata / DJI), corps brut
            q = parse_qs(u.query)
            if n <= 0 or n > (64 << 20):
                return self._json({'erreur': "fichier vide ou trop gros (64 Mo maximum)"}, 400)
            texte = self.rfile.read(n).decode('utf-8', errors='replace')
            try:
                import journal_vol
                J = journal_vol.lire_kml(texte)
                d = dossier_montage(q.get('slug', [''])[0], '_source')
                nom = os.path.basename(q.get('fichier', ['journal.kml'])[0]) or 'journal.kml'
                open(os.path.join(d, 'journal.kml'), 'w', encoding='utf-8').write(texte)
                open(os.path.join(d, 'journal.nom'), 'w', encoding='utf-8').write(nom)
                if os.path.exists(os.path.join(d, 'lien.json')):
                    os.remove(os.path.join(d, 'lien.json'))
                vols = os.path.join(ANALYSES, '_vols'); os.makedirs(vols, exist_ok=True)       # bibliothèque des journaux
                open(os.path.join(vols, re.sub(r'[^\w.\- ]', '_', nom)), 'w', encoding='utf-8').write(texte)
                return self._json({'journal': nom, **journal_vol.resume(J)})
            except ValueError as e:
                return self._json({'erreur': str(e)}, 400)
        if u.path in ('/api/montage/reel', '/api/montage/image'):     # vidéo 4 vues, corps brut
            q = parse_qs(u.query)
            try:
                slug = q.get('slug', [''])[0]
                if u.path == '/api/montage/reel':
                    ext = os.path.splitext(q.get('fichier', [''])[0])[1].lower()
                    if ext not in EXT_VIDEO:
                        return self._json({'erreur': "format de vidéo non pris en charge (" + (ext or "sans extension") + ")"}, 400)
                    if n <= 0 or n > (64 << 30):
                        return self._json({'erreur': "vidéo vide ou trop grosse"}, 400)
                    d = dossier_montage(slug, '_source')
                    for f in os.listdir(d):
                        if f.startswith('vol_reel'):
                            os.remove(os.path.join(d, f))
                    dest = os.path.join(d, 'vol_reel' + ext)
                else:
                    vue, i = q.get('vue', [''])[0], q.get('i', [''])[0]
                    if vue not in ('cam', 'v3d') or not i.isdigit() or n > (16 << 20):
                        return self._json({'erreur': "image refusée"}, 400)
                    dest = os.path.join(dossier_montage(slug, '_images'), f"{vue}_{int(i):05d}.jpg")
            except ValueError as e:
                return self._json({'erreur': str(e)}, 400)
            with open(dest, 'wb') as f:
                reste = n
                while reste > 0:
                    blk = self.rfile.read(min(reste, 1 << 22))
                    if not blk:
                        break
                    f.write(blk); reste -= len(blk)
            return self._json({'ok': True, 'octets': n})
        if u.path == '/api/lieux/ajouter':                  # maquette 3D importée, envoyée telle quelle
            import lieux
            q = parse_qs(u.query)
            if n > lieux.TAILLE_MAX:
                return self._json({'erreur': "fichier trop gros (400 Mo maximum)"}, 400)
            morceaux, reste = [], n
            while reste > 0:
                blk = self.rfile.read(min(reste, 1 << 20))
                if not blk:
                    break
                morceaux.append(blk); reste -= len(blk)
            try:
                os.makedirs(LIEUX, exist_ok=True)
                return self._json(lieux.ajouter(LIEUX, q.get('fichier', [''])[0], b''.join(morceaux), q.get('nom', [''])[0]))
            except Exception as e:
                return self._json({'erreur': str(e)[:300]}, 400)
        body = json.loads(self.rfile.read(n) or b'{}')
        try:
            if u.path == '/api/analyser':
                debut, fin = lire_temps(body.get('debut', '0')) or 0.0, lire_temps(body.get('fin', ''))
                if fin is None or fin <= debut:
                    return self._json({'erreur': "indique une fin après le début (ex. 1:12)"}, 400)
                jid = uuid.uuid4().hex[:8]
                JOBS[jid] = dict(lignes=[], fini=False, ok=False, url=None)
                acteur = str(body.get('acteur', 'auto'))
                if not re.match(r'^(auto|aucun|[0-9.]+,[0-9.]+@[0-9.]+)$', acteur):
                    acteur = 'auto'
                threading.Thread(target=lancer_analyse, args=(JOBS[jid], body.get('video'), body.get('url', '').strip(),
                                                              debut, fin, body.get('nom', '').strip(), acteur), daemon=True).start()
                return self._json({'job': jid})
            if u.path == '/api/apercu':
                return self._json(apercu(body))
            if u.path == '/api/supprimer':
                return self._json(supprimer(body.get('slug')))
            if u.path == '/api/mission':
                return self._json(mission_optimisee(body))
            if u.path == '/api/placement':
                return self._json(placement(body.get('slug'), body))
            if u.path == '/api/relief':
                return self._json(relief_analyse(body.get('slug'), body))
            if u.path == '/api/film/lien':                  # film d'origine retéléchargé (lien d'origine ou nouveau lien)
                slug = os.path.basename(str(body.get('slug', '')))
                src = os.path.join(ANALYSES, slug, 'source.json')
                url = (body.get('url') or '').strip() or (json.load(open(src, encoding='utf-8')).get('url') if os.path.exists(src) else '')
                if not url:
                    return self._json({'erreur': "pas de lien : colle le lien de la vidéo, ou choisis le fichier"}, 400)
                jid = uuid.uuid4().hex[:8]; JOBS[jid] = dict(lignes=["téléchargement de l'extrait…"], fini=False, ok=False)
                threading.Thread(target=recharger_film, args=(JOBS[jid], slug, url, None), daemon=True).start()
                return self._json({'job': jid})
            if u.path == '/api/mission/exportee':           # mission téléchargée par la Carte (celle qui vole)
                return self._json(memoriser_export(body))
            if u.path == '/api/postprod/reinitialiser':
                return self._json(reinitialiser_postprod())
            if u.path == '/api/dossier/ouvrir':             # ouvre un dossier de video2drone dans l'explorateur
                d = os.path.realpath(str(body.get('dossier', '')))
                if not d.startswith(os.path.realpath(DONNEES)) or not os.path.isdir(d):
                    return self._json({'erreur': "dossier inconnu"}, 400)
                if os.name == 'nt':
                    os.startfile(d)
                return self._json({'ok': True})
            if u.path == '/api/import/ouvrir':
                os.makedirs(DOSSIER_IMPORT, exist_ok=True)
                if os.name == 'nt':
                    os.startfile(DOSSIER_IMPORT)
                return self._json({'ok': True, 'dossier': DOSSIER_IMPORT})
            if u.path == '/api/import/filme':
                sl = str(body.get('slug', ''))
                if sl in IMPORT['a_filmer']:
                    IMPORT['a_filmer'].remove(sl)
                return self._json({'ok': True})
            if u.path == '/api/vol/attribuer':              # choix manuel du passage d'une vidéo (-1 = non utilisée)
                vol = os.path.basename(str(body.get('vol', ''))); f = os.path.basename(str(body.get('fichier', '')))
                fj = os.path.join(VOLS, vol, 'videos.json')
                V = json.load(open(fj, encoding='utf-8')) if os.path.exists(fj) else {}
                if f not in V:
                    return self._json({'erreur': "vidéo inconnue"}, 400)
                k = int(body.get('passage', -1))
                for g, x in V.items():                      # un passage = une vidéo
                    if g != f and x.get('passage') == k and k >= 0:
                        x.update(passage=None, manuel=False)
                V[f].update(passage=k if k >= 0 else -1, manuel=True)
                json.dump(V, open(fj, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
                return self._json(ranger_et_monter(vol))
            if u.path == '/api/postprod/retirer':           # extrait retiré de la post-prod (l'analyse reste)
                sl = os.path.basename(str(body.get('slug', '')))
                if not sl or sl.startswith('_') or not os.path.isdir(os.path.join(ANALYSES, sl)):
                    return self._json({'erreur': "extrait inconnu"}, 400)
                shutil.rmtree(os.path.join(ANALYSES, sl, 'montage'), ignore_errors=True)
                for v in os.listdir(VOLS) if os.path.isdir(VOLS) else []:     # plus reconnu dans les vols chargés
                    f = os.path.join(VOLS, v, 'association.json')
                    if os.path.exists(f):
                        A = json.load(open(f, encoding='utf-8'))
                        A['associations'] = [x for x in A.get('associations', []) if x.get('slug') != sl]
                        json.dump(A, open(f, 'w', encoding='utf-8'), ensure_ascii=False)
                return self._json({'ok': True})
            if u.path == '/api/vol/retirer_video':
                vol = os.path.basename(str(body.get('vol', ''))); f = os.path.basename(str(body.get('fichier', '')))
                ch = os.path.join(VOLS, vol, 'videos', f)
                if os.path.exists(ch):
                    os.remove(ch)
                attribuer_videos(vol)
                return self._json({'ok': True})
            if u.path == '/api/vol/associer':
                vol = os.path.basename(str(body.get('vol', '')))
                if not vol or not os.path.exists(os.path.join(VOLS, vol, 'vol.kml')):
                    return self._json({'erreur': "vol inconnu"}, 400)
                jid = uuid.uuid4().hex[:8]
                JOBS[jid] = dict(lignes=["recherche des extraits reproduits pendant ce vol…"], fini=False, ok=False, associations=[])
                threading.Thread(target=associer_vol, args=(JOBS[jid], vol), daemon=True).start()
                return self._json({'job': jid})
            if u.path == '/api/montage/debut':
                d = dossier_montage(body.get('slug'), '_images')
                shutil.rmtree(d, ignore_errors=True); os.makedirs(d, exist_ok=True)
                return self._json({'ok': True})
            if u.path == '/api/montage/lancer' and body.get('reprendre'):     # montage refait sans refilmer
                slug = body.get('slug'); img = dossier_montage(slug, '_images')
                tj = os.path.join(img, 'temps.json')
                if not os.path.exists(tj):
                    return self._json({'erreur': "aucune image filmée gardée pour cet extrait : clique sur « Créer les vidéos »"}, 400)
                n = len(json.load(open(tj, encoding='utf-8')).get('film', []))
                F = json.load(open(tj, encoding='utf-8')).get('film', []); dd = [i for i, x in enumerate(F) if x is not None] or [0, n - 1]
                if not n or not all(os.path.exists(os.path.join(img, f"{v}_{k:05d}.jpg")) for v in ('cam', 'v3d') for k in (dd[0], dd[-1])):
                    return self._json({'erreur': "images filmées incomplètes : clique sur « Créer les vidéos »"}, 400)
                dec = body.get('decalage')
                jid = uuid.uuid4().hex[:8]
                JOBS[jid] = dict(lignes=["montage relancé avec les images déjà filmées…"], fini=False, ok=False, fichiers=[])
                threading.Thread(target=lancer_montage, args=(JOBS[jid], slug, None if dec is None else float(dec), body.get('sim'),
                                                              body.get('lat'), body.get('lon')), daemon=True).start()
                return self._json({'job': jid})
            if u.path == '/api/montage/lancer':
                slug = body.get('slug'); film = body.get('film')
                fps = int(body.get('fps', 30))
                if not isinstance(film, list) or not film or not 10 <= fps <= 60:
                    return self._json({'erreur': "aucune image filmée"}, 400)
                img = dossier_montage(slug, '_images')
                dd = [i for i, x in enumerate(film) if x is not None] or [0, len(film) - 1]      # seules les images du plan sont filmées
                manque = [k for k in (dd[0], dd[-1]) for v in ('cam', 'v3d') if not os.path.exists(os.path.join(img, f"{v}_{k:05d}.jpg"))]
                if manque:
                    return self._json({'erreur': "images filmées incomplètes : relance la vidéo"}, 400)
                film = [None if x is None else float(x) for x in film]
                json.dump(dict(fps=fps, film=film, decor=str(body.get('decor', 'carte 3D'))[:120], recon=str(body.get('recon', 'tracé sur la carte'))[:60]),
                          open(os.path.join(img, 'temps.json'), 'w', encoding='utf-8'), ensure_ascii=False)
                dec = body.get('decalage')
                jid = uuid.uuid4().hex[:8]
                JOBS[jid] = dict(lignes=["montage lancé…"], fini=False, ok=False, fichiers=[])
                threading.Thread(target=lancer_montage, args=(JOBS[jid], slug, None if dec is None else float(dec), body.get('sim'),
                                                              body.get('lat'), body.get('lon')), daemon=True).start()
                return self._json({'job': jid})
            if u.path == '/api/lieux/modifier':
                import lieux
                return self._json(lieux.modifier(LIEUX, body.get('slug'), body))
            if u.path == '/api/lieux/supprimer':
                import lieux
                return self._json(lieux.supprimer(LIEUX, body.get('slug')))
        except Exception as e:
            return self._json({'erreur': str(e)}, 500)
        self.send_error(404)


class Serveur(ThreadingHTTPServer):
    """file d'attente de 128 connexions (5 par défaut : sous Windows, les envois d'images de la vidéo 4 vues
    en rafale étaient refusés → « Failed to fetch » dans la page)."""
    request_queue_size = 128
    daemon_threads = True


def demarrer():
    """Démarre le serveur en tâche de fond. Renvoie (serveur, adresse) ; serveur = None s'il tournait déjà."""
    url = f"http://127.0.0.1:{PORT}/"
    try:
        srv = Serveur(('127.0.0.1', PORT), Handler)
    except OSError:
        return None, url
    installer_exemples()
    threading.Thread(target=lambda: (migrer_vols(), surveiller_import()), daemon=True).start()
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, url


def ouvrir_navigateur(url):
    # adresse neuve à chaque lancement : le navigateur ne peut pas montrer une ancienne copie gardée en mémoire
    if not os.environ.get('V2D_SANS_NAVIGATEUR'):
        webbrowser.open(f"{url}?v={int(time.time())}")


def main():
    srv, url = demarrer()
    if srv is None:
        print(f"video2drone tourne déjà : ouverture de {url}")
        ouvrir_navigateur(url)
        return
    print(f"video2drone {VERSION} est prêt : {url}  (Ctrl+C pour arrêter)")
    print(f"Données : {DONNEES}")
    threading.Timer(0.8, ouvrir_navigateur, args=(url,)).start()
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        srv.shutdown()


if __name__ == '__main__':
    main()
