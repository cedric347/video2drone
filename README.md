# video2drone

Reproduire au drone un mouvement de caméra vu dans un film.

video2drone analyse un plan-séquence (fichier vidéo ou lien), reconstruit la trajectoire de la caméra en 3D, puis
la transforme en mission de vol pour [Litchi](https://flylitchi.com). Le tracé se place sur une carte réelle,
au-dessus du relief LiDAR HD de l'IGN, avant d'être exporté. Tout tourne sur votre ordinateur.

## Installer (Windows 10 / 11, 64 bits)

1. Ouvrez la page **[Releases](../../releases/latest)** et téléchargez `video2drone-x.y.z-setup.exe`.
2. Lancez-le. Aucun droit administrateur n'est demandé.
   Windows peut afficher « Windows a protégé votre ordinateur » : l'application n'est pas signée.
   Cliquez sur **Informations complémentaires**, puis **Exécuter quand même**.
3. video2drone s'ouvre dans votre navigateur. Une petite fenêtre de contrôle reste ouverte :
   la fermer arrête l'application.

Une version **portable** (`video2drone-x.y.z-portable.zip`) est aussi publiée : décompressez-la et lancez
`video2drone.exe`.

Vos analyses, vols et lieux 3D sont rangés dans **Documents\video2drone**.

## Premiers pas

- **Exemple fourni** : *Boogie Nights — ouverture*. Ouvrez-le depuis « Mes analyses » : la visionneuse 3D montre
  le nuage de points du plan, la trajectoire de la caméra et le relief LiDAR du lieu où le tracé est posé.
- **Tracé** : déposez une vidéo ou collez un lien, indiquez le début et la fin de l'extrait, puis « Analyser »
  (une à trois minutes).
- **Carte** : posez le tracé où vous voulez voler, réglez orientation, taille, hauteur et inclinaison, vérifiez
  les obstacles en 3D, puis exportez la mission (CSV Litchi, KML).
- **Post-prod** : importez le journal de vol (KML Airdata ou DJI) et les vidéos du drone pour obtenir une vidéo
  comparative « 4 vues ».

Le relief LiDAR HD et les zones de restriction drones ne couvrent que la France.

## Sécurité

La mission produite est un point de départ. Vérifiez toujours le trajet, les hauteurs et les obstacles sur la
carte 3D, ainsi que la réglementation du lieu, avant de voler. Gardez le drone en vue et la main sur la
radiocommande.

## Depuis les sources

Python 3.11 ou plus récent.

```
pip install -r requirements.txt
curl -L -o moteur/yolox.onnx https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/object_detection_yolox/object_detection_yolox_2022nov.onnx
python lanceur.py
```

Le second téléchargement est le détecteur de personnes et de véhicules (YOLOX-S, 36 Mo).

`python lanceur.py --console` démarre sans fenêtre de contrôle. Les données sont alors rangées à côté des
sources (dossier `analyses/`), ou dans le dossier indiqué par la variable `V2D_DONNEES`.

## Publier une version

Le fichier `.github/workflows/windows.yml` fabrique l'installateur et la version portable sur un poste Windows
de GitHub. Créez une Release (onglet **Releases** → *Draft a new release*, étiquette `v1.0.1` par exemple) :
une dizaine de minutes après sa publication, les deux fichiers y sont attachés.

Le numéro de l'étiquette devient celui de l'application. La fabrication peut aussi se lancer à la main depuis
l'onglet **Actions** (les fichiers sont alors disponibles dans l'onglet de l'exécution, sans Release).

## Organisation

```
lanceur.py          point d'entrée (fenêtre de contrôle, lancement du moteur)
app.py              serveur local et API
moteur/             analyse vidéo, reconstruction, mission Litchi, relief, montage
web/                accueil, visionneuse 3D, carte, thème, bibliothèques
exemples/           analyse d'exemple copiée au premier lancement
packaging/          PyInstaller, Inno Setup, icône
```

Composants et données tiers : voir [TIERS.md](TIERS.md).
