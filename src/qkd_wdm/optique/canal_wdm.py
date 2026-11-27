"""Canal classique : liaison optique cohérente WDM (OptiCommPy) qui transporte les bits CHIFFRÉS.

Configuration de l'exemple OptiCommPy examples/test_WDM_transmission.ipynb (par défaut) :
  11 canaux PDM-16QAM à 32 GBd, filtre RRC (roll-off 0,01), grille 37,5 GHz autour de 193,1 THz, −2 dBm par canal,
  lasers de 100 kHz ; fibre standard de 60 km par défaut (70 km au plus), en UNE travée (0,2 dB/km soit 12 dB,
  D = 16 ps/(nm·km),
  γ = 1,3 W⁻¹km⁻¹ ; l'exemple d'origine fait 700 km = 14 × 50 km),
  équation de Manakov résolue par SSFM (pas adaptatif), EDFA (NF = 4,5 dB) à chaque travée ;
  récepteur cohérent à diversité de polarisation (OL 10 dBm, décalage −128 MHz, rotation π/3), filtre adapté,
  2 échantillons/symbole, compensation de dispersion (EDC), égaliseur MIMO 2×2 (DA-RDE puis RDE, 175 coefficients),
  récupération de phase BPS (N = 25, B = 64).
Les données (chiffré) sont portées par le canal CENTRAL ; les 10 autres canaux portent des symboles aléatoires.

Trame (par polarisation) : 2^17 symboles = préambule pilote connu (24 576) + charge utile + pilotes de fin (6 144).
Les pilotes servent, comme dans un vrai récepteur, à la synchronisation, à l'apprentissage de l'égaliseur, à la
levée des ambiguïtés de phase (k·π/2) et de polarisation et à l'estimation de la variance du bruit. Aucune
information sur la charge utile n'est utilisée par le récepteur.

FEC (OptiCommPy) : LDPC DVB-S2 n = 64 800 de taux 4/5, entrelaceur aléatoire public,
décodage par propagation de croyance (somme-produit) à partir des LLR calculés au récepteur.
"""
from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass

import numpy as np
from scipy.signal import correlate, oaconvolve

logging.getLogger().setLevel(logging.ERROR)

from optic.comm.fec import decodeLDPC, encodeLDPC                          # noqa: E402
from optic.comm.metrics import calcLLR, monteCarloGMI                      # noqa: E402
from optic.comm.modulation import demodulateGray, grayMapping, modulateGray  # noqa: E402
from optic.dsp.carrierRecovery import cpr                                  # noqa: E402
from optic.dsp.core import decimate, finddelay, phaseNoise, pnorm, pulseShape  # noqa: E402
from optic.dsp.equalization import edc, mimoAdaptEqualizer                 # noqa: E402
from optic.models.channels import manakovSSF                               # noqa: E402
from optic.models.devices import basicLaserModel, iqm, pdmCoherentReceiver  # noqa: E402
from optic.utils import parameters                                          # noqa: E402

from qkd_wdm import chemins                                                             # noqa: E402


@dataclass
class ParamWDM:
    M: int = 16
    Rs: float = 32e9
    SpS: int = 16
    n_canaux: int = 11
    grille: float = 37.5e9
    P_dBm: float = -2.0
    largeur_raie: float = 100e3
    roll_off: float = 0.01
    n_coef: int = 1024
    L_km: float = 60.0                      # même longueur que le canal quantique (70 km au plus)
    L_travee: float | None = None          # None : une seule travée de L_km (EDFA en sortie)
    alpha: float = 0.2
    D: float = 16.0
    gamma: float = 1.3
    NF: float = 4.5
    Fc: float = 193.1e12
    n_symboles: int = 2**17
    n_tete: int = 24576
    n_queue: int = 6144
    fec: str | None = "4/5"                  # None : sans FEC ; "4/5" : LDPC DVB-S2 de taux 4/5
    iter_ldpc: int = 50
    espacement_pilotes: int = 32             # 1 symbole pilote tous les N dans la charge utile (0 : aucun)
    segment_phase: int = 256                 # longueur des segments recalés en phase grâce aux pilotes

    def __post_init__(self):
        if not 0 < self.L_km <= 70:
            raise ValueError("liaison de 70 km au plus")

    @property
    def Fs(self) -> float:
        return self.Rs * self.SpS

    @property
    def bits_par_symbole(self) -> int:
        return int(math.log2(self.M))

    @property
    def masque_pilotes_utiles(self) -> np.ndarray:
        """Positions des pilotes insérés dans la charge utile (indices relatifs au début de la charge utile)."""
        n = self.n_symboles - self.n_tete - self.n_queue
        m = np.zeros(n, bool)
        if self.espacement_pilotes:
            m[::self.espacement_pilotes] = True
        return m

    @property
    def bits_par_trame(self) -> int:
        return int((~self.masque_pilotes_utiles).sum()) * 2 * self.bits_par_symbole


N_LDPC = 64800                                  # longueur d'un mot de code LDPC DVB-S2 (bits)
DECALAGE_OL = -128e6                            # décalage en fréquence de l'oscillateur local (Hz)
PUISSANCE_OL_DBM = 10
ROTATION_POLARISATION = np.pi / 3               # rotation de polarisation appliquée au récepteur
COEFFICIENTS_EGALISEUR = 175
CONVERGENCE_EGALISEUR = 2000                    # premiers symboles du préambule, avant convergence de l'égaliseur


def _filtrer(h, x):
    """Équivalent rapide de optic.dsp.core.firFilter (np.convolve mode 'same'), par recouvrement-addition."""
    return np.stack([oaconvolve(x[:, k], h, mode="same") for k in range(x.shape[1])], axis=1)


def _norme(M: int) -> float:
    """Amplitude RMS de la constellation de Gray d'OptiCommPy (avant normalisation)."""
    return np.sqrt(np.mean(np.abs(grayMapping(M, "qam")) ** 2))


def _constellation(M: int) -> np.ndarray:
    return grayMapping(M, "qam") / _norme(M)


def _impulsion_rrc(p: ParamWDM) -> np.ndarray:
    pp = parameters()
    pp.pulseType, pp.nFilterTaps, pp.rollOff, pp.SpS = "rrc", p.n_coef, p.roll_off, p.SpS
    return pulseShape(pp)


def _llr_et_decision(y: np.ndarray, sigma2: float, p: ParamWDM) -> tuple[np.ndarray, np.ndarray]:
    """Décision dure (bits) et LLR des symboles 16-QAM normalisés reçus."""
    bits_dur = demodulateGray(y * _norme(p.M), p.M, "qam")
    bit_map = demodulateGray(grayMapping(p.M, "qam"), p.M, "qam").reshape(-1, p.bits_par_symbole)
    llr = calcLLR(y, sigma2, _constellation(p.M), bit_map, np.ones(p.M) / p.M)
    return bits_dur.astype(np.uint8), llr


# ------------------------------------------------------------------ émetteur WDM (simpleWDMTx avec nos symboles)
def emetteur(symb_centre: np.ndarray, p: ParamWDM, rng: np.random.Generator):
    """Champ WDM (Ns·SpS, 2). symb_centre : (Ns, 2) symboles normalisés du canal central ; les autres canaux portent
    des symboles aléatoires."""
    ns = symb_centre.shape[0]
    const = _constellation(p.M)
    impulsion = _impulsion_rrc(p)
    grille = np.arange(-(p.n_canaux // 2), p.n_canaux // 2 + 1) * p.grille
    t = np.arange(ns * p.SpS)
    Pch = 10 ** (p.P_dBm / 10) * 1e-3
    champ = np.zeros((ns * p.SpS, 2), complex)
    centre = p.n_canaux // 2
    for c in range(p.n_canaux):
        s = symb_centre if c == centre else const[rng.integers(0, p.M, (ns, 2))]
        sur = np.zeros((ns * p.SpS, 2), complex)
        sur[::p.SpS] = s
        x = _filtrer(impulsion, sur)
        x = x / np.max(np.abs(x))
        laser = np.exp(1j * phaseNoise(p.largeur_raie, len(t), 1 / p.Fs, seed=int(rng.integers(2**31))))
        for m in range(2):
            ch = iqm(laser, 0.5 * x[:, m])
            ch = np.sqrt(Pch / 2) * pnorm(ch)
            champ[:, m] += ch * np.exp(1j * 2 * np.pi * grille[c] / p.Fs * t)
    return champ, grille


def fibre(champ, p: ParamWDM, graine: int):
    """Propagation dans la fibre (équation de Manakov, SSFM) avec un EDFA par travée."""
    c = parameters()
    c.Ltotal, c.Lspan, c.alpha, c.D, c.gamma, c.Fc = p.L_km, p.L_travee or p.L_km, p.alpha, p.D, p.gamma, p.Fc
    c.hz, c.maxIter, c.tol, c.nlprMethod, c.maxNlinPhaseRot = 0.5, 5, 1e-5, True, 2e-2
    c.amp, c.NF, c.prgsBar, c.Fs, c.seed = "edfa", p.NF, False, p.Fs, graine
    return manakovSSF(champ, c)


# ------------------------------------------------------------------ récepteur cohérent + DSP (comme le notebook)
def _detection_coherente(champ, grille, p: ParamWDM, graine: int) -> np.ndarray:
    """Canal central : oscillateur local, récepteur à diversité de polarisation, filtre adapté, 2 échantillons par
    symbole, compensation électronique de la dispersion."""
    ns = len(champ)
    lo = parameters()
    lo.P, lo.lw, lo.RIN_var, lo.Ns, lo.Fs, lo.seed = PUISSANCE_OL_DBM, p.largeur_raie, 0, ns, p.Fs, graine
    f_ol = grille[p.n_canaux // 2] + DECALAGE_OL
    sig_lo = basicLaserModel(lo) * np.exp(1j * 2 * np.pi * f_ol / p.Fs * np.arange(ns))
    pd = parameters()
    pd.B, pd.Fs, pd.ideal, pd.seed = p.Rs, p.Fs, True, graine + 1
    rx = pdmCoherentReceiver(champ, sig_lo, ROTATION_POLARISATION, pd)
    rx = _filtrer(_impulsion_rrc(p), rx)                              # filtre adapté
    dec = parameters()
    dec.SpSin, dec.SpSout = p.SpS, 2
    rx = decimate(rx, dec)
    e = parameters()
    e.L, e.D, e.Fc, e.Rs, e.Fs = p.L_km, p.D, p.Fc, p.Rs, 2 * p.Rs
    return edc(rx, e)


def _synchroniser(rx, reference, p: ParamWDM):
    """Retard et échange de polarisations estimés sur les pilotes (comme optic.dsp.core.symbolSync, mode « amp »).
    Renvoie (indices des symboles émis, échange, pilotes réalignés)."""
    r1 = rx[0::2]
    corr = np.zeros((2, 2))
    for n in range(2):
        for m in range(2):
            corr[m, n] = np.max(np.abs(correlate(np.abs(reference[:, m]), np.abs(r1[:, n]), method="fft")))
    echange = np.argmax(corr, axis=0)
    retard = [finddelay(np.abs(reference[:, echange[k]]), np.abs(r1[:, k])) for k in range(2)]
    if max(abs(int(r)) for r in retard) >= p.n_queue:
        raise RuntimeError("retard de synchronisation hors des pilotes")
    idx = np.stack([np.roll(np.arange(len(reference)), -int(retard[k])) for k in range(2)], axis=1)
    ref = np.stack([reference[idx[:, k], echange[k]] for k in range(2)], axis=1)
    return idx, echange, ref


def _egaliser(rx, ref, p: ParamWDM) -> np.ndarray:
    """Égaliseur MIMO 2×2 appris (DA-RDE) sur le préambule puis aveugle (RDE), récupération de phase BPS.
    `ref` (pilotes, 0 sur la charge utile) n'est lu que pendant l'apprentissage."""
    eq = parameters()
    eq.nTaps, eq.SpS, eq.numIter, eq.storeCoeff, eq.M = COEFFICIENTS_EGALISEUR, 2, 5, False, p.M
    apprentissage = p.n_tete - CONVERGENCE_EGALISEUR
    eq.L, eq.prgsBar = [apprentissage, len(ref) - apprentissage], False    # longueur de CHAQUE étape
    eq.alg, eq.mu = ["da-rde", "rde"], [1e-4, 1e-4]
    y = mimoAdaptEqualizer(pnorm(rx), eq, ref)
    c = parameters()
    c.alg, c.M, c.constType, c.N, c.B, c.returnPhases, c.Ts = "bps", p.M, "qam", 25, 64, False, 1 / p.Rs
    return pnorm(cpr(y, c))


def recepteur(champ, grille, reference, p: ParamWDM, graine: int):
    """Symboles du canal central après DSP (Ns, 2), dans l'ordre de la trame émise. `reference` : (Ns, 2) symboles
    pilotes connus, 0 sur la charge utile (le récepteur ne connaît que les pilotes)."""
    rx = _detection_coherente(champ, grille, p, graine)
    idx, echange, ref = _synchroniser(rx, reference, p)
    y = _egaliser(rx, ref, p)
    sortie = np.zeros_like(y)
    for k in range(2):                                                # y[i] correspond au symbole émis idx[i]
        sortie[idx[:, k], echange[k]] = y[:, k]
    return sortie


def _recaler_segments(y, pilotes, utile, m_pil, longueur):
    """Corrige les sauts de cycle (k·π/2) de la récupération de phase : sur chaque segment de `longueur`
    symboles de la charge utile, la rotation qui rapproche le plus les pilotes répartis de leurs valeurs connues."""
    yu, pu = y[utile].copy(), pilotes[utile]
    for m in range(2):
        for d in range(0, len(yu), longueur):
            seg = slice(d, d + longueur)
            k_pil = np.flatnonzero(m_pil[seg]) + d
            if len(k_pil) == 0:
                continue
            err = [np.mean(np.abs(yu[k_pil, m] * 1j**k - pu[k_pil, m]) ** 2) for k in range(4)]
            yu[seg, m] *= 1j ** int(np.argmin(err))
    y = y.copy()
    y[utile] = yu
    return y


def _lever_ambiguite(y, pilotes, masque):
    """Rotation k·π/2 par polarisation, choisie sur les pilotes (préambule)."""
    for m in range(2):
        rot = [np.mean(np.abs(y[masque, m] * 1j**k - pilotes[masque, m]) ** 2) for k in range(4)]
        y[:, m] *= 1j ** int(np.argmin(rot))
    return y


# ------------------------------------------------------------------ transmission d'une suite de bits
@dataclass
class Resultat:
    bits: np.ndarray                       # bits d'information reçus (après FEC éventuelle)
    ber_pre_fec: float
    ber_post_fec: float
    snr_db: float
    trames: int
    trames_ldpc_erronees: int = 0


def _construire_trame(bits, p: ParamWDM, rng):
    """(symboles émis, pilotes connus) : préambule et fin de trame pilotes, pilotes répartis dans la charge utile,
    données sur les autres positions (symboles alternés X, Y)."""
    ns = p.n_symboles
    utile = slice(p.n_tete, ns - p.n_queue)
    m_pil = p.masque_pilotes_utiles
    pil = _constellation(p.M)[rng.integers(0, p.M, (ns, 2))]
    pilotes = np.zeros((ns, 2), complex)
    pilotes[:p.n_tete], pilotes[ns - p.n_queue:] = pil[:p.n_tete], pil[ns - p.n_queue:]
    pu = pilotes[utile].copy()
    pu[m_pil] = pil[utile][m_pil]
    pilotes[utile] = pu
    symb = pilotes.copy()
    su = symb[utile].copy()
    su[~m_pil] = (modulateGray(bits, p.M, "qam") / _norme(p.M)).reshape(-1, 2)
    symb[utile] = su
    return symb, pilotes


def transmettre_trame(bits, p: ParamWDM, graine: int, journal, retour_symboles: bool = False):
    """Une trame à travers la liaison complète (émetteur WDM, SSFM, récepteur cohérent et DSP).
    Renvoie (bits décidés, LLR, BER, SNR, GMI[, symboles de données reçus])."""
    rng = np.random.default_rng(graine)
    utile, m_pil = slice(p.n_tete, p.n_symboles - p.n_queue), p.masque_pilotes_utiles
    symb, pilotes = _construire_trame(bits, p, rng)
    champ, grille = emetteur(symb, p, rng)
    champ = fibre(champ, p, graine + 7)
    y = recepteur(champ, grille, pilotes, p, graine + 11)
    tete = np.zeros(p.n_symboles, bool)
    tete[CONVERGENCE_EGALISEUR:p.n_tete] = True                       # pilotes après convergence
    y = _lever_ambiguite(y, pilotes, tete)
    y = _recaler_segments(y, pilotes, utile, m_pil, p.segment_phase)
    connus = np.zeros(p.n_symboles, bool)                             # SNR et GMI sur les pilotes RÉPARTIS dans
    connus[utile] = m_pil                                             # la charge utile (représentatifs de la trame)
    if not connus.any():
        connus = tete
    sigma2 = float(np.mean(np.abs(y[connus] - pilotes[connus]) ** 2))
    yu = y[utile][~m_pil].reshape(-1)
    bits_dur, llr = _llr_et_decision(yu, sigma2, p)
    gmi = float(np.mean(monteCarloGMI(y[connus], pilotes[connus], p.M, "qam")[0]))
    snr = 10 * np.log10(1 / sigma2)
    ber = float(np.mean(bits_dur != bits))
    journal(f"    trame : SNR {snr:.2f} dB, GMI {gmi:.3f} bit/symb, BER avant FEC {ber:.2e}")
    if retour_symboles:                                               # pour les constellations
        return bits_dur, llr, ber, snr, gmi, yu
    return bits_dur, llr, ber, snr, gmi


def _trame_equivalente(bits, p: ParamWDM, snr_db: float, graine: int, journal):
    """Canal ÉQUIVALENT : mêmes symboles 16-QAM normalisés que la liaison, bruit gaussien circulaire de variance
    σ² = 10^(−SNR/10), SNR = celui MESURÉ sur la liaison complète (calibrer). Même démodulation (décision dure et
    LLR) que le récepteur réel. Hypothèse classique (modèle GN) : bruit ASE + interférence non linéaire ≈ gaussiens.
    Renvoie (bits décidés, LLR)."""
    rng = np.random.default_rng(graine)
    s = modulateGray(bits, p.M, "qam") / _norme(p.M)
    sigma2 = 10 ** (-snr_db / 10)
    y = s + np.sqrt(sigma2 / 2) * (rng.standard_normal(len(s)) + 1j * rng.standard_normal(len(s)))
    bits_dur, llr = _llr_et_decision(y, sigma2, p)
    ber = float(np.mean(bits_dur != bits))
    journal(f"    trame (canal équivalent, SNR {snr_db:.2f} dB) : BER avant FEC {ber:.2e}")
    return bits_dur, llr


def calibrer(p: ParamWDM, graine: int = 0, journal=print) -> dict:
    """SNR, GMI et BER de la liaison COMPLÈTE (SSFM, tous les canaux) mesurés sur UNE trame de données aléatoires ;
    mis en cache dans calibration_fibre.json (une seule simulation longue par jeu de paramètres)."""
    cle = json.dumps({k: getattr(p, k) for k in p.__dataclass_fields__ if k not in ("fec", "iter_ldpc")},
                     sort_keys=True)
    fichier = chemins.CALIBRATION_FIBRE
    cache = json.loads(fichier.read_text(encoding="utf-8")) if fichier.exists() else {}
    if cle in cache:
        journal(f"  calibration en cache : SNR {cache[cle]['snr_db']:.2f} dB, GMI {cache[cle]['gmi']:.3f},"
                f" BER {cache[cle]['ber']:.2e}")
        return cache[cle]
    journal(f"  calibration : une trame sur la liaison complète ({p.n_canaux} canaux, {p.L_km:g} km, SSFM)…")
    bits = np.random.default_rng(graine + 5).integers(0, 2, p.bits_par_trame).astype(np.uint8)
    _, _, ber, snr, gmi = transmettre_trame(bits, p, graine + 4242, journal)
    cache[cle] = {"snr_db": snr, "gmi": gmi, "ber": ber, "bits": int(len(bits))}
    fichier.parent.mkdir(parents=True, exist_ok=True)
    fichier.write_text(json.dumps(cache, indent=1), encoding="utf-8")
    return cache[cle]


# ------------------------------------------------------------------ codage LDPC DVB-S2
def _param_ldpc(p: ParamWDM):
    e = parameters()
    e.mode, e.n, e.R, e.path = "DVBS2", N_LDPC, p.fec, str(chemins.LDPC_ALIST) + "/"
    return e


def _k_ldpc(p: ParamWDM) -> int:
    """Bits d'information par mot de code (taux « num/den »)."""
    num, den = (int(x) for x in p.fec.split("/"))
    return N_LDPC * num // den


def _encoder(bits, p: ParamWDM, rng) -> tuple[np.ndarray, np.ndarray]:
    """(flux codé entrelacé, permutation de l'entrelaceur public)."""
    k = _k_ldpc(p)
    nmots = -(-len(bits) // k)
    info = np.zeros(nmots * k, np.uint8)
    info[:len(bits)] = bits
    code = encodeLDPC(info.reshape(nmots, k).T, _param_ldpc(p))      # (n, nmots)
    flux = np.asarray(code).T.reshape(-1).astype(np.uint8)
    perm = rng.permutation(len(flux))
    return flux[perm], perm


def _decoder(llrs, perm, n_info: int, p: ParamWDM) -> tuple[np.ndarray, int]:
    """(bits d'information décodés, nombre de mots de code non corrigés) ; propagation de croyance (somme-produit)."""
    llr = np.empty(len(perm))
    llr[perm] = llrs                                                  # désentrelacement
    enc = _param_ldpc(p)
    enc.maxIter, enc.alg = p.iter_ldpc, "SPA"
    dec, _, fe = decodeLDPC(llr.reshape(-1, N_LDPC).T, enc)
    bits = np.asarray(dec)[:_k_ldpc(p)].T.reshape(-1)[:n_info].astype(np.uint8)
    return bits, int(np.sum(np.asarray(fe) != 0))


def transmettre(bits: np.ndarray, p: ParamWDM, snr_db: float, *, graine: int = 0, journal=print) -> Resultat:
    """Transmet `bits` (0/1) sur le canal central de la liaison WDM, modélisée par le canal gaussien équivalent au
    SNR `snr_db` mesuré par calibrer() sur la liaison complète ; renvoie les bits reçus et les métriques."""
    bits = np.asarray(bits, np.uint8)
    rng = np.random.default_rng(graine + 99)
    flux, perm = _encoder(bits, p, rng) if p.fec else (bits, None)
    bpt = p.bits_par_trame
    n_trames = -(-len(flux) // bpt)
    emis = np.concatenate([flux, rng.integers(0, 2, n_trames * bpt - len(flux)).astype(np.uint8)])
    recu, llrs = np.zeros(n_trames * bpt, np.uint8), np.zeros(n_trames * bpt)
    for t in range(n_trames):
        trame = slice(t * bpt, (t + 1) * bpt)
        recu[trame], llrs[trame] = _trame_equivalente(emis[trame], p, snr_db, graine + 1000 * t, journal)
    ber_pre = float(np.mean(recu[:len(flux)] != flux))
    if p.fec:
        sortie, erreurs_ldpc = _decoder(llrs[:len(flux)], perm, len(bits), p)
    else:
        sortie, erreurs_ldpc = recu[:len(bits)], 0
    return Resultat(sortie, ber_pre, float(np.mean(sortie != bits)), snr_db, n_trames, erreurs_ldpc)
