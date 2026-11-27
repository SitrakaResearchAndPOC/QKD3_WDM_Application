"""Dossiers du projet (un seul endroit pour tous les chemins).

donnees/     entrées fixes : photo de test, matrices de parité LDPC DVB-S2
resultats/   donnees/ (calculées par scripts/simuler_*.py), figures/ et tableaux de l'article
"""
import pathlib

RACINE = pathlib.Path(__file__).resolve().parents[2]

DONNEES = RACINE / "donnees"
IMAGE_TEST = DONNEES / "entree" / "baobabs_morondava.jpg"      # Allée des Baobabs, F. Vassen, CC BY 2.0
LDPC_ALIST = DONNEES / "ldpc_dvbs2"

RESULTATS = RACINE / "resultats"
DONNEES_CALCULEES = RESULTATS / "donnees"
CLES = DONNEES_CALCULEES / "cles"                                # clés QKD partagées (512, 1024, 2048 bits)
CLES_ARTICLE = CLES / "cles_LDPC_12dB.json"                     # code LDPC irrégulier, 12 dB
CANAL_QUANTIQUE = DONNEES_CALCULEES / "canal_quantique"
FIBRE = DONNEES_CALCULEES / "fibre"                              # points SSFM de la liaison WDM
CALIBRATION_FIBRE = FIBRE / "calibration_fibre.json"            # SNR de la liaison complète (cache)
MULTIMEDIA = DONNEES_CALCULEES / "multimedia"                    # chiffrement, transmission, similarités
LIAISON_WDM = MULTIMEDIA / "liaison_wdm.json"
SIMILARITES = MULTIMEDIA / "similarite_reel_chiffre_dechiffre.csv"
FIGURES = RESULTATS / "figures"
TABLEAUX = RESULTATS / "tableaux_article.md"
