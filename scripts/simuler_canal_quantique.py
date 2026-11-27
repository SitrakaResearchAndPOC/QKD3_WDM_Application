"""Figures 2 et 3 : canal quantique de 60 km simulé avec QKDY (500 fenêtres × 10⁶ impulsions, ≈ 15 min)."""
import json

from qkd_wdm.qkd import canal_quantique

if __name__ == "__main__":
    print(json.dumps(canal_quantique.simuler_et_enregistrer(), indent=1))
