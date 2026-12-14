"""
lanceur.py — point d'entrée de video2drone (et du fichier video2drone.exe).

  video2drone                → démarre le serveur local, ouvre le navigateur et affiche une petite fenêtre de contrôle
  video2drone --console      → même chose, sans fenêtre (journal dans le terminal)
  video2drone --moteur X.py  → usage interne : exécute un script du moteur dans un processus séparé
"""
import os
import runpy
import subprocess
import sys

ICI = getattr(sys, '_MEIPASS', os.path.dirname(os.path.abspath(__file__)))
MOTEUR = os.path.join(ICI, 'moteur')


def _sans_fenetres_console():
    """Sous Windows, les processus lancés (ffmpeg, moteur) ne doivent pas ouvrir de fenêtre noire."""
    if os.name != 'nt':
        return
    origine = subprocess.Popen.__init__

    def init(self, *a, **k):
        k.setdefault('creationflags', 0x08000000)          # CREATE_NO_WINDOW
        origine(self, *a, **k)
    subprocess.Popen.__init__ = init


def executer_moteur(argv):
    """`--moteur script.py args…` : le .exe joue le rôle de l'interpréteur Python pour le moteur."""
    script = os.path.basename(argv[0])
    sys.argv = [os.path.join(MOTEUR, script)] + argv[1:]
    sys.path.insert(0, MOTEUR)
    for flux in (sys.stdout, sys.stderr):
        try:
            flux.reconfigure(encoding='utf-8', errors='replace', line_buffering=True)
        except Exception:
            pass
    runpy.run_path(sys.argv[0], run_name='__main__')


def _journal(dossier):
    """Application sans console : sorties gardées dans un fichier, utile en cas de souci."""
    if sys.stdout is not None and sys.stderr is not None:
        return
    try:
        os.makedirs(dossier, exist_ok=True)
        f = open(os.path.join(dossier, 'journal.txt'), 'a', encoding='utf-8', buffering=1)
    except OSError:
        f = open(os.devnull, 'w')
    sys.stdout = sys.stdout or f
    sys.stderr = sys.stderr or f


def fenetre(app, srv, url):
    import tkinter as tk
    fond, panneau, texte, gris, ambre = '#111214', '#17191c', '#e6e4df', '#8d9196', '#e8a33a'
    racine = tk.Tk()
    racine.title('video2drone')
    racine.configure(bg=fond)
    racine.resizable(False, False)
    try:
        racine.iconphoto(True, tk.PhotoImage(file=os.path.join(ICI, 'web', 'icone64.png')))
    except Exception:
        pass
    police = ('Bahnschrift', 11) if os.name == 'nt' else ('Helvetica', 11)
    petite = (police[0], 9)

    cadre = tk.Frame(racine, bg=fond, padx=22, pady=18)
    cadre.pack()
    titre = tk.Frame(cadre, bg=fond)
    titre.pack(anchor='w')
    for t, c in (('video', texte), ('2', ambre), ('drone', texte)):
        tk.Label(titre, text=t, fg=c, bg=fond, font=(police[0], 18, 'bold')).pack(side='left')
    tk.Label(cadre, text=f'version {app.VERSION}', fg=gris, bg=fond, font=petite).pack(anchor='w')
    etat = tk.Label(cadre, text=f'En marche  ·  {url}', fg=texte, bg=fond, font=police)
    etat.pack(anchor='w', pady=(14, 2))
    tk.Label(cadre, text=f'Données : {app.DONNEES}', fg=gris, bg=fond, font=petite, wraplength=380, justify='left').pack(anchor='w')

    boutons = tk.Frame(cadre, bg=fond)
    boutons.pack(anchor='w', pady=(16, 0))

    def bouton(txt, cmd, principal=False):
        b = tk.Button(boutons, text=txt, command=cmd, font=police, relief='flat', bd=0, padx=14, pady=6, cursor='hand2',
                      bg=ambre if principal else panneau, fg='#141414' if principal else texte,
                      activebackground='#f0b24a' if principal else '#22252a', activeforeground='#141414' if principal else texte)
        b.pack(side='left', padx=(0, 8))
        return b

    def dossier():
        os.makedirs(app.DONNEES, exist_ok=True)
        if os.name == 'nt':
            os.startfile(app.DONNEES)
        else:
            subprocess.Popen(['xdg-open', app.DONNEES])

    def quitter():
        etat.config(text='Arrêt…')
        racine.update_idletasks()
        try:
            srv.shutdown()
        except Exception:
            pass
        racine.destroy()

    bouton('Ouvrir', lambda: app.ouvrir_navigateur(url), principal=True)
    bouton('Dossier des données', dossier)
    bouton('Quitter', quitter)
    tk.Label(cadre, text='Fermer cette fenêtre arrête video2drone.', fg=gris, bg=fond, font=petite).pack(anchor='w', pady=(14, 0))
    racine.protocol('WM_DELETE_WINDOW', quitter)
    racine.after(700, lambda: app.ouvrir_navigateur(url))
    racine.mainloop()


def main():
    _sans_fenetres_console()
    args = sys.argv[1:]
    if args[:1] == ['--moteur']:
        return executer_moteur(args[1:])
    sys.path.insert(0, ICI)
    import app
    _journal(app.DONNEES)
    srv, url = app.demarrer()
    if srv is None:                                   # déjà ouvert : on montre simplement la page
        app.ouvrir_navigateur(url)
        return
    print(f'video2drone {app.VERSION} : {url} · données : {app.DONNEES}')
    if '--console' not in args:
        try:
            return fenetre(app, srv, url)
        except Exception as e:                        # pas d'affichage graphique : mode console
            print('fenêtre de contrôle indisponible :', e)
    app.ouvrir_navigateur(url)
    try:
        import time
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        srv.shutdown()


if __name__ == '__main__':
    import multiprocessing
    multiprocessing.freeze_support()
    main()
