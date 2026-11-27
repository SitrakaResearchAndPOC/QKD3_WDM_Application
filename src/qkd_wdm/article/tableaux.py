"""Tableaux de l'article, recalculés à partir de resultats/donnees/ :
  1. production des clés partagées par le BB84 en clé finie (12 dB, code LDPC irrégulier) ;
  2. similarité avec le média d'origine (clé de 2048 bits) ;
et les deux constats du texte : les 12 médias traversent la liaison WDM sans erreur (étiquette GCM valide), et
l'étiquette GCM est rejetée pour toutes les clés dont un bit est inversé.

Programme : scripts/ecrire_tableaux.py
"""
from __future__ import annotations

import json

import numpy as np

from qkd_wdm import chemins
from qkd_wdm.multimedia.experiences import BIT1_INVERSE, BONNE_CLE, CHIFFRE, CRITERES_BALAYAGE, lire_similarites

MEDIA_EN = {"texte": "text", "image": "image", "audio": "audio", "video": "video"}
LIGNES_TABLEAU_2 = (("Text: byte correlation", "texte", "corr_octets", "{:.4f}"),
                    ("Text: bit correlation", "texte", "corr_bits", "{:.4f}"),
                    ("Image: MSE", "image", "MSE", "{:,.1f}"),
                    ("Image: PSNR (dB)", "image", "PSNR", "{:.2f}"),
                    ("Image: SSIM", "image", "SSIM", "{:.4f}"),
                    ("Image: NPCR (%)", "image", "NPCR", "{:.2f}"),
                    ("Image: UACI (%)", "image", "UACI", "{:.2f}"),
                    ("Audio: spectrogram SSIM", "audio", "SSIM_spectro", "{:.4f}"),
                    ("Audio: correlation", "audio", "corr", "{:.4f}"),
                    ("Audio: SNR (dB)", "audio", "SNR", "{:.2f}"),
                    ("Audio: segmental SNR (dB)", "audio", "SNR_seg", "{:.2f}"),
                    ("Video: frame SSIM", "video", "image_SSIM", "{:.4f}"),
                    ("Video: NPCR (%)", "video", "image_NPCR", "{:.2f}"))


def tableau_1() -> list[str]:
    """Tableau 1 (Markdown) : production des clés partagées."""
    cles = json.loads(chemins.CLES_ARTICLE.read_text(encoding="utf-8"))
    lignes = ["| Target key (bits) | Sifted key (bits) | Sacrificed fraction | Estimated QBER |"
              " Reconciliation leakage (bits) | Secure length ℓ (bits) | Identical keys |", "|---" * 7 + "|"]
    for c in cles.values():
        lignes.append(f"| {c['cible']} | {c['n_tamise']:,} | {c['fraction_sacrifiee']:.2f} | {100 * c['qber_estime']:.2f} %"
                      f" | {c['fuite_ec']:,} | {c['longueur_max']:,} |"
                      f" {'yes' if c['cle_alice_hex'] == c['cle_bob_hex'] else 'no'} |")
    return lignes


def _valeur(critere: str, v: float, fmt: str) -> str:
    if critere in ("PSNR", "SNR") and v >= 100:            # médias identiques
        return "∞"
    return f"{v:g}" if v == round(v) else fmt.format(v)    # valeurs exactes (0, 1, 35) écrites sans décimales


def tableau_2() -> list[str]:
    """Tableau 2 (Markdown) : similarité avec le média d'origine."""
    comp = lire_similarites()
    lignes = ["| Medium and criterion | AES-GCM ciphertext | Decrypted, correct key | Decrypted, key with bit 1 flipped |",
              "|---|---|---|---|"]
    for libelle, media, critere, fmt in LIGNES_TABLEAU_2:
        cellules = [_valeur(critere, comp[media, cas, 2048][critere], fmt) for cas in (CHIFFRE, BONNE_CLE, BIT1_INVERSE)]
        lignes.append(f"| {libelle} | " + " | ".join(cellules) + " |")
    return lignes


def bilan_liaison() -> list[str]:
    """Transmission des 12 chiffrés sur la liaison WDM : erreurs et étiquette GCM, par média et par clé."""
    b = json.loads(chemins.LIAISON_WDM.read_text(encoding="utf-8"))
    lignes = [f"SNR {b['snr_db']:.2f} dB, BER before LDPC {b['ber_pre_fec']:.2e}, after LDPC {b['ber_post_fec']:.2e},"
              f" uncorrected LDPC codewords: {b['mots_ldpc_errones']}.", "",
              "| Medium | Key (bits) | Erroneous ciphertext bits | GCM tag |", "|---|---|---|---|"]
    for nom, m in b["medias"].items():
        lignes.append(f"| {MEDIA_EN[nom.split('_')[0]]} | {m['cle_bits']} | {m['bits_errones_chiffre']} |"
                      f" {'valid' if m['etiquette_valide'] else 'rejected'} |")
    return lignes


def rejets_gcm() -> list[str]:
    """Part des clés dont un bit est inversé pour lesquelles l'étiquette GCM est rejetée."""
    lignes = ["| Medium | Key (bits) | Keys tested | Rejected by GCM |", "|---|---|---|---|"]
    for media in CRITERES_BALAYAGE:
        z = np.load(chemins.MULTIMEDIA / f"balayage_{media}.npz")
        for n in (512, 1024, 2048):
            valide = z[f"{n}_GCM_etiquette_valide"]
            lignes.append(f"| {MEDIA_EN[media]} | {n} | {len(valide)} | {100 * (1 - valide.mean()):.2f} % |")
    return lignes


def ecrire() -> str:
    """Écrit resultats/tableaux_article.md et renvoie son texte."""
    texte = ["# Tables of the article", "",
             "## Table 1. Production of the shared keys by finite-key BB84 (12 dB, irregular LDPC code)", "",
             *tableau_1(), "", "## Table 2. Similarity with the original medium (2048-bit key)", "", *tableau_2(), "",
             "## Transmission of the 12 ciphertexts over the 60 km WDM link", "", *bilan_liaison(), "",
             "## Keys with one flipped bit: GCM tag check", "", *rejets_gcm(), ""]
    chemins.TABLEAUX.write_text("\n".join(texte), encoding="utf-8")
    return "\n".join(texte)
