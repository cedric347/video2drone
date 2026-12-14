#!/usr/bin/env python3
"""
lecture_video.py — correctif de la lecture des vidéos (appelé par video2drone.py).

verifier_extrait(args) : avant l'extraction, lit la durée réelle de la vidéo ; arrête l'analyse avec un message
  clair si l'extrait commence après la fin, et raccourcit l'extrait s'il dépasse la fin.
reessayer(args) : si la lecture rapide n'a donné aucune image (horodatages inhabituels, copies DJI Fly ou téléphone),
  relit la vidéo en cherchant le début après ouverture (plus lent, plus tolérant) ; sinon message clair.
"""
import os, re, shutil, subprocess, sys
import numpy as np


def ffmpeg():
    exe = shutil.which('ffmpeg')
    if exe is None:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    return exe


def infos(chemin):
    p = subprocess.run([ffmpeg(), '-hide_banner', '-i', chemin], capture_output=True, text=True,
                       encoding='utf-8', errors='replace')
    err = p.stderr or ''
    m = re.search(r'Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)', err)
    duree = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]) if m else None
    v = re.search(r'Stream #[^\n]*Video:\s*(\w+)', err)
    return dict(duree=duree, codec=v[1] if v else None)


def mmss(s):
    s = max(0.0, float(s))
    return f"{int(s // 60)}:{int(s % 60):02d}"


def _capture(args):
    return args.input.lower().endswith(('.mjpeg', '.mjpg'))


def verifier_extrait(args):
    if _capture(args):
        return
    nom = os.path.basename(args.input)
    if not os.path.exists(args.input):
        sys.exit(f"vidéo introuvable : {args.input}")
    mj = os.path.join(args.out, 'images.mjpeg')
    if os.path.exists(mj) and os.path.getsize(mj) == 0:
        os.remove(mj)                                   # extraction précédente vide
    i = infos(args.input)
    if i['codec'] is None:
        sys.exit(f"« {nom} » ne contient pas d'image lisible (fichier incomplet ou copie interrompue ?). "
                 f"Essaie de l'ouvrir dans un lecteur vidéo, ou copie l'original depuis la carte SD du drone.")
    d = i['duree']
    if not d:
        return
    a = float(args.clip_start or 0.0)
    if a >= d - 0.5:
        sys.exit(f"la vidéo « {nom} » dure {mmss(d)} : l'extrait demandé commence à {mmss(a)}, après la fin. "
                 f"Choisis un extrait entre 0:00 et {mmss(d)}.")
    if args.clip_end is not None and args.clip_end > d:
        print(f"la vidéo dure {mmss(d)} : extrait raccourci à {mmss(a)}–{mmss(d)}", flush=True)
        args.clip_end = d
    if args.clip_end is not None and args.clip_end - a < 2:
        sys.exit(f"extrait trop court ({args.clip_end - a:.1f} s) : la vidéo dure {mmss(d)}.")


def _lire_mjpeg(chemin):
    """Lecteur indépendant de drone_path : coupe entre FF D9 et FF D8 FF, en-tête JFIF ou non."""
    import cv2
    raw = open(chemin, 'rb').read()
    soi, eoi = b'\xff\xd8\xff', b'\xff\xd9'
    starts = [0] if raw.startswith(soi) else []
    i = raw.find(eoi + soi)
    while i != -1:
        starts.append(i + 2)
        i = raw.find(eoi + soi, i + 2)
    starts.append(len(raw))
    out = []
    for a, b in zip(starts[:-1], starts[1:]):
        im = cv2.imdecode(np.frombuffer(raw[a:b], np.uint8), cv2.IMREAD_COLOR)
        if im is not None:
            out.append(im)
    return out


def reessayer(args):
    nom = os.path.basename(args.input)
    if _capture(args):
        sys.exit(f"aucune image lisible dans la capture « {nom} ».")
    a = float(args.clip_start or 0.0)
    mj = os.path.join(args.out, 'images.mjpeg')
    print("lecture rapide sans résultat : nouvelle lecture, plus lente…", flush=True)
    cmd = [ffmpeg(), '-v', 'error', '-y', '-i', args.input, '-ss', str(a)]
    if args.clip_end:
        cmd += ['-t', str(args.clip_end - a)]
    cmd += ['-vf', f'fps={args.fps},scale={args.max_width}:-2', '-q:v', '3', '-f', 'mjpeg', mj]
    subprocess.run(cmd, check=False)
    frames = _lire_mjpeg(mj) if os.path.exists(mj) and os.path.getsize(mj) > 0 else []
    if not frames:
        if os.path.exists(mj):
            os.remove(mj)
        d = infos(args.input)['duree']
        fin = mmss(args.clip_end) if args.clip_end else 'fin'
        sys.exit(f"aucune image lue dans « {nom} » (extrait {mmss(a)}–{fin}"
                 + (f", la vidéo dure {mmss(d)}" if d else "") + "). Vérifie qu'elle s'ouvre dans un lecteur vidéo ; "
                 "sinon copie l'original depuis la carte SD du drone.")
    times = float(args.start) + np.arange(len(frames)) / args.fps
    return frames, times
