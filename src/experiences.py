"""Chiffrement AES-GCM des médias avec les clés QKD, et similarité avec le média d'origine.

  - chiffré relu comme un média de même forme, comparé au média d'origine ;
  - clé dont un bit est inversé : pour chaque bit i de la clé (1 … N), le chiffré est déchiffré avec la clé K ⊕ e_i
    (étiquette GCM rejetée) et le clair non authentifié est comparé au média d'origine ;
  - vidéo : critères image et audio IMAGE PAR IMAGE.
"""
from __future__ import annotations

import os
import zlib

import numpy as np

import aes_long as al
import similarite as S
from medias import Media

CRITERES_BALAYAGE = {
    "texte": ("corr_bits", "corr_octets", "corr_bloc_256"),
    "image": ("MSE", "PSNR", "SSIM", "corr"),
    "audio": ("SSIM_spectro", "corr", "SNR"),
}
CRITERES_COMPLETS = {
    "texte": ("corr_octets", "corr_bloc_256", "corr_bits"),
    "image": ("MSE", "PSNR", "SSIM", "corr", "NPCR", "UACI", "entropie", "corr_voisins_h", "corr_voisins_v",
              "corr_voisins_d"),
    "audio": ("SSIM_spectro", "corr", "SNR", "SNR_seg", "STOI"),
    "video": ("image_MSE", "image_PSNR", "image_SSIM", "image_corr", "image_NPCR", "image_UACI", "image_entropie",
              "image_corr_voisins_h", "image_corr_voisins_v", "image_corr_voisins_d", "audio_SSIM_spectro",
              "audio_corr", "audio_SNR", "audio_SNR_seg", "audio_STOI"),
}


def nonce_media(type_media: str) -> bytes:
    """Nonce GCM public (96 bits) reproductible, propre à chaque média."""
    graine = zlib.crc32(f"{type_media}|GCM".encode())
    return np.random.default_rng(graine).integers(0, 256, al.TAILLE_NONCE, dtype=np.uint8).tobytes()


def chiffrer_media(m: Media, cle: bytes) -> bytes:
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
    d = S.mesurer(m, autre, avec_stoi=False)
    return {k: d[k] for k in CRITERES_BALAYAGE[m.type]}


def _lot_cles_inversees(m: Media, cle: bytes, chiffre: bytes, indices) -> list[dict]:
    lignes = []
    for i in indices:
        d, ok = dechiffrer_verifier(m, al.inverser_bit(cle, int(i)), chiffre)
        lignes.append({**_criteres_balayage(m, d), "etiquette_valide": float(ok)})
    return lignes


def balayage_bit_inverse(m: Media, cle: bytes, pas: int = 1) -> dict:
    """Critères de similarité pour chaque clé dont un bit est inversé (bit n° 1 … N, un bit sur `pas`)."""
    from joblib import Parallel, delayed
    chiffre = chiffrer_media(m, cle)
    indices = np.arange(0, 8 * len(cle), pas)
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


def similarite_complete(m: Media, autre: Media) -> dict:
    """Tous les critères entre le média d'origine `m` et `autre` (son chiffré relu comme média, ou un déchiffré)."""
    if m.type == "video":
        d = S.mesurer(m, autre)
        a, b = m.donnees["images"], autre.donnees["images"]
        d["image_NPCR"], d["image_UACI"] = S.npcr_uaci(a, b)
        d["image_entropie"] = S.entropie(b)
        for direc in ("h", "v", "d"):
            d[f"image_corr_voisins_{direc}"] = float(np.mean([S.corr_voisins(x, direc) for x in b]))
    else:
        d = S.mesurer(m, autre, complet=True)
    return {k: d[k] for k in CRITERES_COMPLETS[m.type]}


def video_par_image(reel: Media, autre: Media) -> dict:
    """Courbes par image : critères image + critères audio du segment de même durée."""
    d = {f"image_{k}": v for k, v in S.video_par_image(reel, autre).items()}
    d.update({f"audio_{k}": v for k, v in S.video_audio_par_image(reel, autre).items()})
    return d
