"""Canal classique WDM : SNR de la liaison simulée par SSFM (équation de Manakov) et modèle GN (figure 5).

  - balayage de la puissance par canal (−24 à +9 dBm) à 60 km ;
  - balayage de la distance (10 à 60 km, pas de 10 km) à −18 dBm par canal (régime limité par le bruit ASE) ;
  - modèle GN (Poggiolini, OptiCommPy) : SNR théorique en fonction de la puissance.
Chaque point SSFM (une trame de données aléatoires sur le canal central, 11 canaux) est enregistré dans
resultats/donnees/fibre/points/ : un calcul interrompu reprend où il s'était arrêté.

Programme : scripts/simuler_fibre.py (≈ 3 min par point manquant)
"""
from __future__ import annotations

import pathlib
import time

import numpy as np

from qkd_wdm.optique import canal_wdm as cw
from qkd_wdm import chemins

L_REF = 60.0                                         # km : même longueur que le canal quantique
P_DISTANCE = -18.0                                   # dBm par canal pour le balayage en distance
PUISSANCES = [float(x) for x in np.arange(-24, 10.1, 3)]
DISTANCES = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
POINTS = chemins.FIBRE / "points"


def param_point(P: float, L: float) -> cw.ParamWDM:
    """Liaison d'un point SSFM : sans FEC, trame courte de 2^15 symboles."""
    return cw.ParamWDM(fec=None, P_dBm=P, L_km=L, n_symboles=2**15, n_tete=8192, n_queue=2048)


def fichier_point(P: float, L: float) -> pathlib.Path:
    """Fichier de cache du point (P, L)."""
    return POINTS / f"P{P:+.1f}_L{L:g}.npz"


def point_ssfm(P: float, L: float, journal=print) -> dict:
    """SNR, GMI, TEB avant FEC et symboles reçus d'une trame SSFM (lus dans le cache s'ils existent)."""
    f = fichier_point(P, L)
    if f.exists():
        z = np.load(f)
        return {k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files}
    p = param_point(P, L)
    graine = int(round(10 * (P + 50))) * 1000 + int(L)                 # graine positive, propre au point
    bits = np.random.default_rng(graine).integers(0, 2, p.bits_par_trame).astype(np.uint8)
    t = time.time()
    _, _, ber, snr, gmi, y = cw.transmettre_trame(bits, p, graine + 7, lambda s: None, retour_symboles=True)
    r = {"P": P, "L": L, "snr_db": snr, "gmi": gmi, "teb": ber, "bits": len(bits), "symboles": y[:6000]}
    POINTS.mkdir(parents=True, exist_ok=True)
    np.savez(f, **r)
    journal(f"  SSFM P = {P:+.1f} dBm, L = {L:g} km : SNR {snr:.2f} dB, GMI {gmi:.3f}, TEB {ber:.2e}"
            f" ({time.time() - t:.0f} s)")
    return r


def snr_modele_gn(puissances, L: float = L_REF) -> np.ndarray:
    """SNR (dB) du modèle GN : OSNR dans 12,5 GHz ramené à la bande du signal (SNR = OSNR·Bref/Rs)."""
    from optic.comm.metrics import GNmodel_OSNR
    from optic.utils import parameters
    p = param_point(0, L)
    c = parameters()
    c.Ltotal, c.Lspan, c.alpha, c.D, c.gamma, c.Fc, c.NF = L, L, p.alpha, p.D, p.gamma, p.Fc, p.NF
    osnr, _, _ = GNmodel_OSNR(p.Rs, p.n_canaux, p.grille, np.asarray(puissances, float), c, Bref=12.5e9)
    return 10 * np.log10(osnr * 12.5e9 / p.Rs)


def points_puissance() -> list[dict]:
    """Points SSFM du balayage en puissance à 60 km."""
    return [point_ssfm(P, L_REF) for P in PUISSANCES]


def points_distance() -> list[dict]:
    """Points SSFM du balayage en distance à −18 dBm par canal."""
    return [point_ssfm(P_DISTANCE, L) for L in DISTANCES]
