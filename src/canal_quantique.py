"""Canal quantique de 60 km : BB84 à états leurres sur un canal variable dans le temps (figures 2 à 4).

Modèle analytique (Ma, Qi, Zhao, Lo, PRA 72, 012326, 2005 ; taux GLLP) :
  α(t) = ᾱ + Δα·[0,7·sin(2πt/400 s) + 0,3·b₁(t)],  e_d(t) = ē_d + ΔQ·[0,7·cos(2πt/600 s) + 0,3·b₂(t)]
  (b₁, b₂ : bruits d'Ornstein-Uhlenbeck normalisés) ; η(t) = 10^(−α(t)·L/10)·η_d ;
  Q_λ = Y₀ + 1 − e^(−ηλ),  E_λ·Q_λ = e₀Y₀ + e_d·(1 − e^(−ηλ)) ;
  bornes états leurres sur Y₁ et e₁ ;  R = q·{Q₁[1 − H₂(e₁)] − f_EC·Q_μ·H₂(E_μ)}.
ē_d est ajusté pour que le QBER moyen E_μ vaille 3 %.

Simulation avec QKDY (bibliothèque qkdpy) : pour chaque fenêtre de 2 s, un objet qkdpy.QuantumChannel est construit
avec α et e_d de la fenêtre ; 10⁶ impulsions (signal μ, leurre ν, vide) le traversent (opérations de
QuantumChannel.transmit, vectorisées) ; gains et taux d'erreur sont MESURÉS, puis le taux de clé est calculé.

Usage : python src/canal_quantique.py      -> resultats/canal_quantique/canal_quantique_qkdpy.npz
"""
from __future__ import annotations

import functools
import json
import time

import numpy as np

import chemins

PARAM = {"L_km": 60.0, "alpha_moy_dB_km": 0.20, "delta_alpha_dB_km": 0.05, "qber_moyen": 0.03, "delta_qber": 0.01,
         "Y0": 1e-5, "eta_d": 0.15, "dt_s": 0.01, "T_s": 1000.0, "mu": 0.5, "nu": 0.1, "f_EC": 1.16, "q": 0.5,
         "e0": 0.5, "graine": 42}
PROPORTIONS = (0.6, 0.3, 0.1)                     # impulsions signal, leurre, vide
FENETRE_S = 2.0
IMPULSIONS_PAR_FENETRE = 1_000_000


# ------------------------------------------------------------------ modèle analytique
def h2(x):
    """Entropie binaire."""
    x = np.clip(x, 1e-12, 1 - 1e-12)
    return -x * np.log2(x) - (1 - x) * np.log2(1 - x)


def ornstein_uhlenbeck(n: int, dt: float, tau: float, rng) -> np.ndarray:
    """Bruit corrélé dans le temps (temps de corrélation tau), normalisé à un écart-type 1."""
    a = np.exp(-dt / tau)
    x = np.empty(n)
    x[0] = rng.standard_normal()
    e = rng.standard_normal(n) * np.sqrt(1 - a * a)
    for i in range(1, n):
        x[i] = a * x[i - 1] + e[i]
    return x / x.std()


def gains(eta, e_d, lam, p):
    """(Q_λ, E_λ) : gain et taux d'erreur de l'intensité λ."""
    q = p["Y0"] + 1 - np.exp(-eta * lam)
    eq = p["e0"] * p["Y0"] + e_d * (1 - np.exp(-eta * lam))
    return q, eq / q


def taux_cle(eta, e_d, p):
    """Taux de clé sécurisée (bit par impulsion), BB84 à états leurres asymptotique (GLLP + Ma 2005)."""
    mu, nu, y0 = p["mu"], p["nu"], p["Y0"]
    q_mu, e_mu = gains(eta, e_d, mu, p)
    q_nu, e_nu = gains(eta, e_d, nu, p)
    y1 = mu / (mu * nu - nu ** 2) * (q_nu * np.exp(nu) - q_mu * np.exp(mu) * nu ** 2 / mu ** 2
                                     - (mu ** 2 - nu ** 2) / mu ** 2 * y0)
    e1 = np.clip((e_nu * q_nu * np.exp(nu) - p["e0"] * y0) / (y1 * nu), 0, 0.5)
    q1 = y1 * mu * np.exp(-mu)
    r = p["q"] * (q1 * (1 - h2(e1)) - p["f_EC"] * q_mu * h2(e_mu))
    return np.maximum(r, 0.0), {"Q_mu": q_mu, "E_mu": e_mu, "Y1": y1, "e1": e1, "Q1": q1}


def simuler(p: dict = PARAM) -> dict:
    """Séries temporelles α(t), e_d(t), QBER et taux de clé du modèle analytique (pas Δt = 10 ms)."""
    rng = np.random.default_rng(p["graine"])
    t = np.arange(0, p["T_s"], p["dt_s"])
    b1 = ornstein_uhlenbeck(len(t), p["dt_s"], 20.0, rng)
    b2 = ornstein_uhlenbeck(len(t), p["dt_s"], 30.0, rng)
    alpha = p["alpha_moy_dB_km"] + p["delta_alpha_dB_km"] * np.clip(0.7 * np.sin(2 * np.pi * t / 400) + 0.3 * b1,
                                                                     -1, 1)
    perte = alpha * p["L_km"]
    eta = 10 ** (-perte / 10) * p["eta_d"]
    var_ed = p["delta_qber"] * np.clip(0.7 * np.cos(2 * np.pi * t / 600) + 0.3 * b2, -1, 1)
    bas, haut = 0.0, 0.2                         # ē_d tel que le QBER moyen vaille qber_moyen (dichotomie)
    for _ in range(60):
        ed = (bas + haut) / 2
        if gains(eta, ed + var_ed, p["mu"], p)[1].mean() < p["qber_moyen"]:
            bas = ed
        else:
            haut = ed
    e_d = ed + var_ed
    r, g = taux_cle(eta, e_d, p)
    return {"t": t, "alpha": alpha, "perte_dB": perte, "eta": eta, "e_d": e_d, "R": r, "ed_moyen": ed, **g}


def qber_distance(ed_moyen: float, p: dict = PARAM) -> dict:
    """QBER nominal E_μ et QBER des impulsions à un photon e₁ en fonction de la distance (paramètres fixes)."""
    L = np.arange(0.0, 200.01, 0.5)
    eta = 10 ** (-p["alpha_moy_dB_km"] * L / 10) * p["eta_d"]
    _, g = taux_cle(eta, np.full_like(L, ed_moyen), p)
    return {"L_km": L, "E_mu": g["E_mu"], "e1": g["e1"]}


# ------------------------------------------------------------------ simulation avec QKDY (qkdpy)
INTERVALLE_IMPULSIONS = 1e-9                     # pulse_interval par défaut de QuantumChannel.transmit_batch
RAC2 = np.sqrt(0.5)
_A = np.array([1, 0, RAC2, RAC2], dtype=complex)    # |0>, |1>, |+>, |->  (indice 2·base + bit)
_B = np.array([0, 1, RAC2, -RAC2], dtype=complex)


@functools.cache
def _qkdpy():
    """Import de qkdpy (journalisation réduite aux erreurs, configurée une seule fois)."""
    import qkdpy
    from qkdpy.utils.logging_config import configure_logging
    configure_logging("ERROR")
    return qkdpy


def canal_fenetre(alpha: float, e_d: float, p: dict):
    """Canal qkdpy d'une fenêtre. Le désalignement e_d est porté par le bruit dépolarisant (niveau 3/2·e_d)."""
    return _qkdpy().QuantumChannel(distance=p["L_km"], loss_coefficient=float(alpha), dark_count_rate=p["Y0"] / 2,
                          detector_efficiency=p["eta_d"], misalignment_error=float(e_d),
                          noise_model="depolarizing", noise_level=1.5 * float(e_d))


def _ry(a, b, theta):
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return c * a - s * b, s * a + c * b


def _pauli(a, b, i: np.ndarray, rng) -> None:
    """X, Y ou Z (tirage uniforme) sur les impulsions d'indices i (en place)."""
    k = rng.integers(0, 3, i.size)
    ai, bi = a[i], b[i]
    a[i] = np.where(k == 0, bi, np.where(k == 1, -1j * bi, ai))
    b[i] = np.where(k == 0, ai, np.where(k == 1, 1j * ai, -bi))


def _tirage(rng, n: int, p: float) -> np.ndarray:
    return np.flatnonzero(rng.random(n) < p) if p > 0 else np.empty(0, dtype=int)


def appliquer_bruit(canal, a, b, rng, rang: np.ndarray):
    """Dérive, phase, désalignement, bruit thermique et bruit dépolarisant de QuantumChannel.transmit, appliqués à
    toutes les impulsions à la fois ; rang = position de l'impulsion dans la séquence émise."""
    n = a.size
    t = rang * INTERVALLE_IMPULSIONS
    a, b = _ry(a, b, np.mod(rng.normal(0, canal.polarization_drift_rate, n) * t, 2 * np.pi))
    b = b * np.exp(1j * rng.normal(0, canal.phase_fluctuation_rate, n) * t)
    i = _tirage(rng, n, canal.misalignment_error)
    a[i], b[i] = _ry(a[i], b[i], -0.1 + 0.2 * rng.random(i.size))
    _pauli(a, b, _tirage(rng, n, canal.thermal_noise_factor), rng)
    _pauli(a, b, _tirage(rng, n, canal.noise_level), rng)
    return a, b


def proba_un(a, b, base: np.ndarray) -> np.ndarray:
    """P(résultat 1) dans la base mesurée (règle de Born)."""
    x = np.where(base == 0, b, (a - b) * RAC2)
    return np.minimum(x.real ** 2 + x.imag ** 2, 1.0)


def session(canal, n: int, p: dict, rng) -> dict:
    """n impulsions BB84 à états leurres à travers le canal qkdpy ; gains et taux d'erreur MESURÉS."""
    intens = np.array([p["mu"], p["nu"], 0.0])
    k = rng.choice(3, size=n, p=PROPORTIONS)
    nph = rng.poisson(intens[k])
    bit, base_a, base_b = rng.integers(0, 2, n), rng.integers(0, 2, n), rng.integers(0, 2, n)
    n_arr = rng.binomial(nph, 1.0 - canal.loss)
    arr = np.flatnonzero(n_arr > 0)
    i = 2 * base_a[arr] + bit[arr]
    a, b = appliquer_bruit(canal, _A[i], _B[i], rng, rang=arr)
    p1 = np.zeros(n)
    p1[arr] = proba_un(a, b, base_b[arr])
    c1 = rng.binomial(n_arr, p1)
    c0 = n_arr - c1
    eta_d = canal.detector_efficiency
    clic0 = (rng.binomial(c0, eta_d) > 0) | (rng.random(n) < canal.dark_count_rate)
    clic1 = (rng.binomial(c1, eta_d) > 0) | (rng.random(n) < canal.dark_count_rate)
    det = clic0 | clic1
    b_bit = np.where(clic1 & ~clic0, 1, np.where(clic0 & ~clic1, 0, rng.integers(0, 2, n)))
    tamis = det & (base_a == base_b)
    err = tamis & (b_bit != bit)
    out = {}
    for j, nom in enumerate(("mu", "nu", "vide")):
        m = k == j
        out[f"Q_{nom}"] = det[m].mean()
        out[f"E_{nom}"] = err[m].sum() / max(1, tamis[m].sum())
        out[f"clics_{nom}"] = int(det[m].sum())
    out["qber_tamise"] = err.sum() / max(1, tamis.sum())
    return out


def taux_mesure(m: dict, p: dict) -> dict:
    """Bornes états leurres et taux GLLP calculés sur les grandeurs MESURÉES d'une session."""
    mu, nu = p["mu"], p["nu"]
    y0, q_mu, e_mu, q_nu, e_nu = m["Q_vide"], m["Q_mu"], m["E_mu"], m["Q_nu"], m["E_nu"]
    y1 = mu / (mu * nu - nu ** 2) * (q_nu * np.exp(nu) - q_mu * np.exp(mu) * nu ** 2 / mu ** 2
                                     - (mu ** 2 - nu ** 2) / mu ** 2 * y0)
    if y1 <= 0:
        return {"Y1": 0.0, "e1": 0.5, "R": 0.0}
    e1 = float(np.clip((e_nu * q_nu * np.exp(nu) - 0.5 * y0) / (y1 * nu), 0, 0.5))
    q1 = y1 * mu * np.exp(-mu)
    r = p["q"] * (q1 * (1 - h2(e1)) - p["f_EC"] * q_mu * h2(e_mu))
    return {"Y1": float(y1), "e1": e1, "R": float(max(r, 0.0))}


def simuler_qkdpy(fenetre_s: float = FENETRE_S, n_impulsions: int = IMPULSIONS_PAR_FENETRE,
                  p: dict = PARAM, journal=print) -> dict:
    """Une session qkdpy par fenêtre ; comparaison avec le modèle analytique et la formule simplifiée de qkdpy."""
    _qkdpy()
    from qkdpy.protocols.key_rate import DecoyStateParameters, SecretKeyRate
    serie = simuler(p)
    t = serie["t"]
    pas = int(round(fenetre_s / p["dt_s"]))
    rng = np.random.default_rng(p["graine"] + 1)
    lignes, t0 = [], time.time()
    for d in range(0, len(t), pas):
        sl = slice(d, d + pas)
        a, e_d = float(serie["alpha"][sl].mean()), float(serie["e_d"][sl].mean())
        canal = canal_fenetre(a, e_d, p)
        m = session(canal, n_impulsions, p, rng)
        r = taux_mesure(m, p)
        r_ana, g = taux_cle(np.array([(1 - canal.loss) * p["eta_d"]]), np.array([e_d]), p)
        r_qkdpy = SecretKeyRate.decoy_bb84(DecoyStateParameters(
            distance_km=p["L_km"], channel_loss_db_km=a, detector_efficiency=p["eta_d"], dark_count_prob=p["Y0"],
            misalignment_error=e_d, mean_photon_number=p["mu"], decoy_intensity=p["nu"],
            fraction_signal=PROPORTIONS[0], fraction_decoy=PROPORTIONS[1]))
        lignes.append({"t": float(t[sl].mean()), "alpha": a, "e_d": e_d, "perte_dB": -10 * np.log10(1 - canal.loss),
                       **m, **r, "R_analytique": float(r_ana[0]), "E_mu_analytique": float(g["E_mu"][0]),
                       "R_qkdpy_formule": float(r_qkdpy)})
        if len(lignes) % 50 == 0:
            journal(f"  {len(lignes)} fenêtres : QBER mesuré {100 * m['E_mu']:.2f} %, R {r['R']:.2e}"
                    f" ({time.time() - t0:.0f} s)")
    return {k: np.array([ligne[k] for ligne in lignes]) for k in lignes[0]}


def main() -> None:
    chemins.CANAL_QUANTIQUE.mkdir(parents=True, exist_ok=True)
    r = simuler_qkdpy(journal=lambda x: print(x, flush=True))
    np.savez_compressed(chemins.CANAL_QUANTIQUE / "canal_quantique_qkdpy.npz", **r)
    resume = {"fenetre_s": FENETRE_S, "impulsions_par_fenetre": IMPULSIONS_PAR_FENETRE, "fenetres": int(len(r["t"])),
              "QBER_moyen_mesure": float(r["E_mu"].mean()), "R_moyen_mesure": float(r["R"].mean()),
              "R_moyen_analytique": float(r["R_analytique"].mean()),
              "R_moyen_formule_qkdpy": float(r["R_qkdpy_formule"].mean())}
    (chemins.CANAL_QUANTIQUE / "resume_qkdpy.json").write_text(json.dumps(resume, indent=1), encoding="utf-8")
    print(json.dumps(resume, indent=1))


if __name__ == "__main__":
    main()
