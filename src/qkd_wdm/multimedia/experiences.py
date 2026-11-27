"""Chiffrement AES-GCM des médias avec les clés QKD, et similarité avec le média d'origine.

  - chiffré relu comme un média de même forme, comparé au média d'origine ;
  - clé dont un bit est inversé : pour chaque bit i de la clé (1 … N), le chiffré est déchiffré avec la clé K ⊕ e_i
    (étiquette GCM rejetée) et le clair non authentifié est comparé au média d'origine ;
  - vidéo : critères image et audio IMAGE PAR IMAGE.
"""
from __future__ import annotations

import csv
import os
import zlib

import numpy as np
from joblib import Parallel, delayed

from qkd_wdm.chiffrement import aes_long as al
from qkd_wdm import chemins
from qkd_wdm.multimedia import similarite
from qkd_wdm.multimedia.medias import Media

# Les trois comparaisons avec le média d'origine (libellés du fichier de similarités)
CHIFFRE = "chiffré AES-GCM"
BONNE_CLE = "déchiffré, bonne clé (reçu après la fibre)"
BIT1_INVERSE = "déchiffré, bit 1 de la clé inversé (rejeté par GCM)"
CAS = (CHIFFRE, BONNE_CLE, BIT1_INVERSE)
ENTETE_SIMILARITES = ["média", "comparaison avec le média réel", "clé (bits)", "critère", "valeur"]

# Critères tracés dans les figures 6 à 8 (une clé dont un bit est inversé, pour chaque bit)
CRITERES_BALAYAGE = {
    "texte": ("corr_bits", "corr_octets", "corr_bloc_256"),
    "image": ("MSE", "PSNR", "SSIM", "corr"),
    "audio": ("SSIM_spectro", "corr", "SNR"),
}
# Critères de la figure 9 et du tableau 2 (chiffré, bonne clé, bit 1 inversé)
CRITERES_SIMILARITE = {
    "texte": ("corr_octets", "corr_bits"),
    "image": ("MSE", "PSNR", "SSIM", "corr", "NPCR", "UACI"),
    "audio": ("SSIM_spectro", "corr", "SNR", "SNR_seg"),
    "video": ("image_PSNR", "image_SSIM", "image_corr", "image_NPCR", "audio_SSIM_spectro", "audio_corr",
              "audio_SNR"),
}


def nonce_media(type_media: str) -> bytes:
    """Nonce GCM public (96 bits) reproductible, propre à chaque média."""
    graine = zlib.crc32(f"{type_media}|GCM".encode())
    return np.random.default_rng(graine).integers(0, 256, al.TAILLE_NONCE, dtype=np.uint8).tobytes()


def chiffrer_media(m: Media, cle: bytes) -> bytes:
    """Chiffré AES-GCM ‖ étiquette du média sérialisé."""
    return al.gcm_chiffrer(cle, nonce_media(m.type), m.octets())


def vue_chiffre(m: Media, chiffre: bytes) -> Media:
    """Le chiffré relu comme un média de même forme (sans l'étiquette GCM de 16 octets)."""
    return m.depuis_octets(chiffre[:len(m.octets())])


def dechiffrer_verifier(m: Media, cle: bytes, chiffre: bytes) -> tuple[Media, bool]:
    """(média déchiffré, étiquette GCM valide). Le récepteur REJETTE le média si l'étiquette est fausse ; le clair
    non authentifié est gardé pour mesurer ce qu'il contiendrait."""
    clair, ok = al.gcm_dechiffrer(cle, nonce_media(m.type), chiffre)
    return m.depuis_octets(clair[:len(m.octets())]), ok


def _criteres_balayage(m: Media, autre: Media) -> dict:
    d = similarite.mesurer(m, autre)
    return {k: d[k] for k in CRITERES_BALAYAGE[m.type]}


def _lot_cles_inversees(m: Media, cle: bytes, chiffre: bytes, indices) -> list[dict]:
    lignes = []
    for i in indices:
        d, ok = dechiffrer_verifier(m, al.inverser_bit(cle, int(i)), chiffre)
        lignes.append({**_criteres_balayage(m, d), "etiquette_valide": float(ok)})
    return lignes


def balayage_bit_inverse(m: Media, cle: bytes) -> dict:
    """Critères de similarité et validité de l'étiquette GCM pour chaque clé dont un bit est inversé (bit n° 1 … N)."""
    chiffre = chiffrer_media(m, cle)
    indices = np.arange(8 * len(cle))
    lots = np.array_split(indices, max(1, min(len(indices), 8 * (os.cpu_count() or 1))))
    res = None
    for _ in range(2):                  # sous Windows, le pool de processus de joblib casse parfois (WinError 6)
        try:
            res = Parallel(n_jobs=-1)(delayed(_lot_cles_inversees)(m, cle, chiffre, lot) for lot in lots)
            break
        except Exception:
            from joblib.externals.loky import get_reusable_executor
            get_reusable_executor().shutdown(wait=True)
    if res is None:                     # dernier recours : calcul séquentiel
        res = [_lot_cles_inversees(m, cle, chiffre, lot) for lot in lots]
    lignes = [x for r in res for x in r]
    sortie = {k: np.array([ligne[k] for ligne in lignes]) for k in (*CRITERES_BALAYAGE[m.type], "etiquette_valide")}
    sortie["bit"] = indices + 1                                  # numérotation 1 … N
    return sortie


def criteres_similarite(m: Media, autre: Media) -> dict:
    """Critères de CRITERES_SIMILARITE entre le média d'origine `m` et `autre` (chiffré relu comme média, ou
    déchiffré)."""
    d = similarite.mesurer(m, autre)
    if m.type == "video":
        d["image_NPCR"] = similarite.npcr_uaci(m.donnees["images"], autre.donnees["images"])[0]
    elif m.type == "image":
        d["NPCR"], d["UACI"] = similarite.npcr_uaci(m.donnees["image"], autre.donnees["image"])
    return {k: d[k] for k in CRITERES_SIMILARITE[m.type]}


def video_par_image(reel: Media, autre: Media) -> dict:
    """Courbes par image : critères image + critères audio du segment de même durée."""
    d = {f"image_{k}": v for k, v in similarite.video_par_image(reel, autre).items()}
    d.update({f"audio_{k}": v for k, v in similarite.video_audio_par_image(reel, autre).items()})
    return d


def lire_similarites() -> dict:
    """{(média, cas, taille de clé): {critère: valeur}} depuis le fichier de similarités."""
    comp = {}
    with open(chemins.SIMILARITES, encoding="utf-8") as fh:
        for ligne in csv.DictReader(fh, delimiter=";"):
            cle = (ligne[ENTETE_SIMILARITES[0]], ligne[ENTETE_SIMILARITES[1]], int(ligne[ENTETE_SIMILARITES[2]]))
            comp.setdefault(cle, {})[ligne[ENTETE_SIMILARITES[3]]] = float(ligne[ENTETE_SIMILARITES[4]])
    return comp
