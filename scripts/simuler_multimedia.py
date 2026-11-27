"""Figures 6 à 15 et tableau 2 : médias chiffrés par AES-GCM (clés QKD), transmis sur la liaison WDM, comparés au
média d'origine (≈ 35 min ; le décodage LDPC d'OptiCommPy demande ≈ 7 Go de mémoire libre)."""
import argparse

from qkd_wdm.multimedia import chaine

if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--nouvelles-cles", action="store_true",
                   help="refaire l'échange de clés BB84 (projet de clé finie qkdy_src_skr_version2 nécessaire)")
    a.add_argument("--fec", default="4/5", choices=("4/5", "aucune"),
                   help="LDPC DVB-S2 4/5 ; « aucune » si la mémoire manque (mêmes médias reçus : aucune erreur à 32 dB)")
    a = a.parse_args()
    chaine.executer(a.nouvelles_cles, None if a.fec == "aucune" else a.fec)
