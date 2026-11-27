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

FEC optionnelle (OptiCommPy) : LDPC DVB-S2 n = 64 800 (taux 3/4, 4/5 ou 5/6), entrelaceur aléatoire public,
décodage par propagation de croyance (somme-produit) à partir des LLR calculés au récepteur.
"""
from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass

import numpy as np
from scipy.signal import oaconvolve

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

import chemins                                                             # noqa: E402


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
    fec: str | None = "4/5"                  # None : sans FEC ; "3/4", "4/5", "5/6" : LDPC DVB-S2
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


def _filtrer(h, x):
    """Équivalent rapide de optic.dsp.core.firFilter (np.convolve mode 'same'), par recouvrement-addition."""
    return np.stack([oaconvolve(x[:, k], h, mode="same") for k in range(x.shape[1])], axis=1)


def _constellation(M):
    c = grayMapping(M, "qam")
    return c / np.sqrt(np.mean(np.abs(c) ** 2))


# ------------------------------------------------------------------ émetteur WDM (simpleWDMTx avec nos symboles)
def emetteur(symb_centre: np.ndarray, p: ParamWDM, rng: np.random.Generator):
    """Champ WDM (Ns·SpS, 2). symb_centre : (Ns, 2) symboles normalisés du canal central."""
    ns = symb_centre.shape[0]
    const = _constellation(p.M)
    pp = parameters()
    pp.pulseType, pp.nFilterTaps, pp.rollOff, pp.SpS = "rrc", p.n_coef, p.roll_off, p.SpS
    impulsion = pulseShape(pp)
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
    c = parameters()
    c.Ltotal, c.Lspan, c.alpha, c.D, c.gamma, c.Fc = p.L_km, p.L_travee or p.L_km, p.alpha, p.D, p.gamma, p.Fc
    c.hz, c.maxIter, c.tol, c.nlprMethod, c.maxNlinPhaseRot = 0.5, 5, 1e-5, True, 2e-2
    c.amp, c.NF, c.prgsBar, c.Fs, c.seed = "edfa", p.NF, False, p.Fs, graine
    return manakovSSF(champ, c)


# ------------------------------------------------------------------ récepteur cohérent + DSP (comme le notebook)
def recepteur(champ, grille, reference, p: ParamWDM, graine: int):
    """Symboles du canal central après DSP (Ns, 2), alignés sur la trame émise. `reference` : (Ns, 2) symboles
    pilotes connus, 0 sur la charge utile (le récepteur ne connaît que les pilotes)."""
    centre = p.n_canaux // 2
    ns = len(champ)
    lo = parameters()
    lo.P, lo.lw, lo.RIN_var, lo.Ns, lo.Fs, lo.seed = 10, p.largeur_raie, 0, ns, p.Fs, graine
    FO = -128e6
    sig_lo = basicLaserModel(lo) * np.exp(1j * 2 * np.pi * (grille[centre] + FO) / p.Fs * np.arange(ns))
    pd = parameters()
    pd.B, pd.Fs, pd.ideal, pd.seed = p.Rs, p.Fs, True, graine + 1
    rx = pdmCoherentReceiver(champ, sig_lo, np.pi / 3, pd)
    pp = parameters()
    pp.pulseType, pp.nFilterTaps, pp.rollOff, pp.SpS = "rrc", p.n_coef, p.roll_off, p.SpS
    rx = _filtrer(pulseShape(pp), rx)                               # filtre adapté
    dec = parameters()
    dec.SpSin, dec.SpSout = p.SpS, 2
    rx = decimate(rx, dec)
    e = parameters()
    e.L, e.D, e.Fc, e.Rs, e.Fs = p.L_km, p.D, p.Fc, p.Rs, 2 * p.Rs
    rx = edc(rx, e)
    # synchronisation sur les pilotes (comme optic.dsp.core.symbolSync, mode 'amp'), échange de polarisations
    from scipy import signal
    r1 = rx[0::2]
    corr = np.zeros((2, 2))
    for n in range(2):
        for m in range(2):
            corr[m, n] = np.max(np.abs(signal.correlate(np.abs(reference[:, m]), np.abs(r1[:, n]), method="fft")))
    echange = np.argmax(corr, axis=0)
    retard = [finddelay(np.abs(reference[:, echange[k]]), np.abs(r1[:, k])) for k in range(2)]
    idx = np.stack([np.roll(np.arange(len(reference)), -int(retard[k])) for k in range(2)], axis=1)
    ref = np.stack([reference[idx[:, k], echange[k]] for k in range(2)], axis=1)
    # égaliseur MIMO 2×2 : apprentissage (DA-RDE) sur les pilotes du début de trame (préambule ; avec le
    # retard circulaire, les tout premiers symboles peuvent être des pilotes de fin, connus aussi), puis RDE aveugle.
    # `ref` (puissance unité sur les pilotes, 0 sur la charge utile) n'est lu que pendant l'apprentissage.
    assert max(abs(int(r)) for r in retard) < p.n_queue, "retard de synchronisation hors des pilotes"
    eq = parameters()
    eq.nTaps, eq.SpS, eq.numIter, eq.storeCoeff, eq.M = 175, 2, 5, False, p.M
    eq.L, eq.prgsBar = [p.n_tete - 2000, len(ref) - (p.n_tete - 2000)], False   # longueur de CHAQUE étape
    eq.alg, eq.mu = ["da-rde", "rde"], [1e-4, 1e-4]
    y = mimoAdaptEqualizer(pnorm(rx), eq, ref)
    c = parameters()
    c.alg, c.M, c.constType, c.N, c.B, c.returnPhases, c.Ts = "bps", p.M, "qam", 25, 64, False, 1 / p.Rs
    y = pnorm(cpr(y, c))
    # remise dans l'ordre de la trame émise : y[i] correspond au symbole idx[i]
    sortie = np.zeros_like(y)
    for k in range(2):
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
    gmi: float
    trames: int
    trames_ldpc_erronees: int = 0


def transmettre_trame(bits, p: ParamWDM, graine: int, journal, retour_symboles: bool = False):
    """Une trame à travers la liaison complète (émetteur WDM, SSFM, récepteur cohérent et DSP)."""
    rng = np.random.default_rng(graine)
    const = _constellation(p.M)
    ns, k = p.n_symboles, p.bits_par_symbole
    utile = slice(p.n_tete, ns - p.n_queue)
    symb = np.zeros((ns, 2), complex)
    pilotes = np.zeros((ns, 2), complex)
    pil = const[rng.integers(0, p.M, (ns, 2))]
    pilotes[:p.n_tete], pilotes[ns - p.n_queue:] = pil[:p.n_tete], pil[ns - p.n_queue:]
    m_pil = p.masque_pilotes_utiles
    pu = pilotes[utile].copy()
    pu[m_pil] = pil[utile][m_pil]                                     # pilotes répartis dans la charge utile
    pilotes[utile] = pu
    symb[:] = pilotes
    s = modulateGray(bits, p.M, "qam") / np.sqrt(np.mean(np.abs(grayMapping(p.M, "qam")) ** 2))
    su = symb[utile].copy()
    su[~m_pil] = s.reshape(-1, 2)                                     # données, symboles alternés X, Y
    symb[utile] = su
    champ, grille = emetteur(symb, p, rng)
    champ = fibre(champ, p, graine + 7)
    y = recepteur(champ, grille, pilotes, p, graine + 11)
    tete = np.zeros(ns, bool)
    tete[2000:p.n_tete] = True                                        # pilotes après convergence
    y = _lever_ambiguite(y, pilotes, tete)
    y = _recaler_segments(y, pilotes, utile, m_pil, p.segment_phase)
    connus = np.zeros(ns, bool)                                       # SNR et GMI sur les pilotes RÉPARTIS dans
    connus[utile] = m_pil                                             # la charge utile (représentatifs de la trame)
    if not connus.any():
        connus = tete
    sigma2 = float(np.mean(np.abs(y[connus] - pilotes[connus]) ** 2))
    yu = y[utile][~m_pil].reshape(-1)
    bits_dur = demodulateGray(yu * np.sqrt(np.mean(np.abs(grayMapping(p.M, "qam")) ** 2)), p.M, "qam")
    bit_map = demodulateGray(grayMapping(p.M, "qam"), p.M, "qam").reshape(-1, k)
    llr = calcLLR(yu, sigma2, const, bit_map, np.ones(p.M) / p.M)
    gmi, _ = monteCarloGMI(y[connus], pilotes[connus], p.M, "qam")
    snr = 10 * np.log10(1 / sigma2)
    ber = float(np.mean(bits_dur != bits))
    journal(f"    trame : SNR {snr:.2f} dB, GMI {np.mean(gmi):.3f} bit/symb, BER avant FEC {ber:.2e}")
    if retour_symboles:                                               # pour les constellations
        return bits_dur.astype(np.uint8), llr, ber, snr, float(np.mean(gmi)), yu
    return bits_dur.astype(np.uint8), llr, ber, snr, float(np.mean(gmi))


def _trame_equivalente(bits, p: ParamWDM, snr_db: float, graine: int, journal):
    """Canal ÉQUIVALENT : mêmes symboles 16-QAM normalisés que la liaison, bruit gaussien circulaire de variance
    σ² = 10^(−SNR/10), SNR = celui MESURÉ sur la liaison complète (calibrer). Même démodulation (décision dure et
    LLR) que le récepteur réel. Hypothèse classique (modèle GN) : bruit ASE + interférence non linéaire ≈ gaussiens."""
    rng = np.random.default_rng(graine)
    const = _constellation(p.M)
    norme = np.sqrt(np.mean(np.abs(grayMapping(p.M, "qam")) ** 2))
    s = modulateGray(bits, p.M, "qam") / norme
    sigma2 = 10 ** (-snr_db / 10)
    y = s + np.sqrt(sigma2 / 2) * (rng.standard_normal(len(s)) + 1j * rng.standard_normal(len(s)))
    bits_dur = demodulateGray(y * norme, p.M, "qam")
    bit_map = demodulateGray(grayMapping(p.M, "qam"), p.M, "qam").reshape(-1, p.bits_par_symbole)
    llr = calcLLR(y, sigma2, const, bit_map, np.ones(p.M) / p.M)
    ber = float(np.mean(bits_dur != bits))
    journal(f"    trame (canal équivalent, SNR {snr_db:.2f} dB) : BER avant FEC {ber:.2e}")
    return bits_dur.astype(np.uint8), llr, ber, snr_db, float("nan")


def calibrer(p: ParamWDM, graine: int = 0, journal=print) -> dict:
    """SNR, GMI et BER de la liaison COMPLÈTE (SSFM, tous les canaux) mesurés sur UNE trame de données aléatoires ;
    mis en cache dans calibration_fibre.json (une seule simulation longue par jeu de paramètres)."""
    cle = json.dumps({k: getattr(p, k) for k in p.__dataclass_fields__ if k not in ("fec", "iter_ldpc")},
                     sort_keys=True)
    cache = json.loads(chemins.CALIBRATION_FIBRE.read_text(encoding="utf-8")) if chemins.CALIBRATION_FIBRE.exists() else {}
    if cle in cache:
        journal(f"  calibration en cache : SNR {cache[cle]['snr_db']:.2f} dB, GMI {cache[cle]['gmi']:.3f},"
                f" BER {cache[cle]['ber']:.2e}")
        return cache[cle]
    journal(f"  calibration : une trame sur la liaison complète ({p.n_canaux} canaux, {p.L_km:g} km, SSFM)…")
    bits = np.random.default_rng(graine + 5).integers(0, 2, p.bits_par_trame).astype(np.uint8)
    _, _, ber, snr, gmi = transmettre_trame(bits, p, graine + 4242, journal)
    cache[cle] = {"snr_db": snr, "gmi": gmi, "ber": ber, "bits": int(len(bits))}
    chemins.CALIBRATION_FIBRE.parent.mkdir(parents=True, exist_ok=True)
    chemins.CALIBRATION_FIBRE.write_text(json.dumps(cache, indent=1), encoding="utf-8")
    return cache[cle]


def _param_ldpc(p: ParamWDM):
    e = parameters()
    e.mode, e.n, e.R, e.path = "DVBS2", 64800, p.fec, str(chemins.LDPC_ALIST) + "/"
    return e


def transmettre(bits: np.ndarray, p: ParamWDM | None = None, graine: int = 0, journal=print,
                canal: str = "complet", snr_db: float | None = None) -> Resultat:
    """Transmet `bits` (0/1) sur le canal central de la liaison WDM ; renvoie les bits reçus et les métriques.
    canal = "complet" : chaque trame traverse la simulation SSFM ; "equivalent" : canal gaussien au SNR `snr_db`
    mesuré par calibrer() (quelques secondes au lieu de ~10 min par trame)."""
    p = p or ParamWDM()
    if canal == "equivalent" and snr_db is None:
        raise ValueError("canal équivalent : donner snr_db (voir calibrer)")
    bits = np.asarray(bits, np.uint8)
    n_info = len(bits)
    rng = np.random.default_rng(graine + 99)
    if p.fec:
        enc = _param_ldpc(p)
        num, den = int(p.fec[0]), int(p.fec[2])
        kldpc = 64800 * num // den
        nmots = -(-n_info // kldpc)
        info = np.zeros(nmots * kldpc, np.uint8)
        info[:n_info] = bits
        code = encodeLDPC(info.reshape(nmots, kldpc).T, enc)          # (n, nmots)
        flux = np.asarray(code).T.reshape(-1).astype(np.uint8)
        perm = rng.permutation(len(flux))                              # entrelaceur public
        flux = flux[perm]
    else:
        flux = bits
    bpt = p.bits_par_trame
    n_trames = -(-len(flux) // bpt)
    recu = np.zeros(n_trames * bpt, np.uint8)
    llrs = np.zeros(n_trames * bpt)
    emis = np.concatenate([flux, rng.integers(0, 2, n_trames * bpt - len(flux)).astype(np.uint8)])
    snrs, gmis = [], []
    for t in range(n_trames):
        morceau = emis[t * bpt:(t + 1) * bpt]
        if canal == "equivalent":
            b, llr, _, s, g = _trame_equivalente(morceau, p, snr_db, graine + 1000 * t, journal)
        else:
            journal(f"  trame {t + 1}/{n_trames} ({bpt} bits, {p.n_canaux} canaux, {p.L_km:g} km)")
            b, llr, _, s, g = transmettre_trame(morceau, p, graine + 1000 * t, journal)
        recu[t * bpt:(t + 1) * bpt], llrs[t * bpt:(t + 1) * bpt] = b, llr
        snrs.append(s)
        gmis.append(g)
    ber_pre = float(np.mean(recu[:len(flux)] != flux))
    erreurs_ldpc = 0
    if p.fec:
        llr = np.empty(len(flux))
        llr[perm] = llrs[:len(flux)]                                     # désentrelacement
        enc.maxIter, enc.alg = p.iter_ldpc, "SPA"
        dec, _, fe = decodeLDPC(llr.reshape(nmots, 64800).T, enc)
        erreurs_ldpc = int(np.sum(np.asarray(fe) != 0))
        sortie = np.asarray(dec)[:kldpc].T.reshape(-1)[:n_info].astype(np.uint8)
    else:
        sortie = recu[:n_info]
    gmi = float("nan") if all(np.isnan(gmis)) else float(np.nanmean(gmis))
    return Resultat(sortie, ber_pre, float(np.mean(sortie != bits)), float(np.mean(snrs)), gmi, n_trames, erreurs_ldpc)
