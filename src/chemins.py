"""Dossiers du projet (un seul endroit pour tous les chemins)."""
import pathlib

RACINE = pathlib.Path(__file__).resolve().parent.parent
DONNEES_ENTREE = RACINE / "donnees_entree"            # photo de test (Allée des Baobabs)
LDPC_ALIST = RACINE / "ldpc_alist"                    # matrices de parité LDPC DVB-S2 (OptiCommPy)
RESULTATS = RACINE / "resultats"
CLES = RESULTATS / "cles"                             # clés QKD partagées (512, 1024, 2048 bits)
CANAL_QUANTIQUE = RESULTATS / "canal_quantique"
FIBRE = RESULTATS / "fibre"                           # points SSFM de la liaison WDM
MULTIMEDIA = RESULTATS / "multimedia"                 # chiffrement, transmission et similarités des médias
FIGURES = RESULTATS / "figures"                       # figures de l'article
CALIBRATION_FIBRE = FIBRE / "calibration_fibre.json"  # SNR de la liaison complète (cache de canal_wdm.calibrer)
