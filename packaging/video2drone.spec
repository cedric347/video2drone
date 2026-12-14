# PyInstaller — application en un dossier (démarrage rapide), emballée ensuite par Inno Setup sous Windows.
#   pyinstaller packaging/video2drone.spec --noconfirm
import glob
import os

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

RACINE = os.path.abspath(os.path.join(SPECPATH, '..'))
moteur = sorted(os.path.splitext(os.path.basename(f))[0] for f in glob.glob(os.path.join(RACINE, 'moteur', '*.py')))

datas = [
    (os.path.join(RACINE, 'web'), 'web'),
    (os.path.join(RACINE, 'moteur'), 'moteur'),          # scripts du moteur lancés par « --moteur », et le détecteur
    (os.path.join(RACINE, 'exemples'), 'exemples'),
    (os.path.join(RACINE, 'app.py'), '.'),
]
datas += collect_data_files('imageio_ffmpeg')          # ffmpeg fourni avec imageio-ffmpeg
hidden = moteur + ['app'] + collect_submodules('yt_dlp') + ['scipy.optimize', 'scipy.signal', 'scipy.sparse.linalg']

a = Analysis(
    [os.path.join(RACINE, 'lanceur.py')],
    pathex=[RACINE, os.path.join(RACINE, 'moteur')],
    datas=datas,
    hiddenimports=hidden,
    excludes=['matplotlib', 'pandas', 'IPython', 'jupyter', 'notebook', 'pytest', 'PyQt5', 'PySide6', 'sympy'],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name='video2drone',
    icon=os.path.join(SPECPATH, 'icone.ico'),
    console=False,
    version=os.path.join(SPECPATH, 'version.txt') if os.path.exists(os.path.join(SPECPATH, 'version.txt')) else None,
)
coll = COLLECT(exe, a.binaries, a.datas, name='video2drone', upx=False)
