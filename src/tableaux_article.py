"""Tableaux 1 et 2 de l'article, recalculés à partir des données de resultats/ :
  1. production des clés partagées par le BB84 en clé finie (12 dB, code LDPC irrégulier) ;
  2. similarité avec le média d'origine (clé de 2048 bits).

Usage : python src/tableaux_article.py        -> resultats/tableaux_article.md
"""
from __future__ import annotations

import json

import chemins
from figures_article import lire_similarites
from multimedia import BIT1_INVERSE, BONNE_CLE, CHIFFRE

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
    cles = json.loads((chemins.CLES / "cles_LDPC_12dB.json").read_text(encoding="utf-8"))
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
    comp = lire_similarites()
    lignes = ["| Medium and criterion | AES-GCM ciphertext | Decrypted, correct key | Decrypted, key with bit 1 flipped |",
              "|---|---|---|---|"]
    for libelle, media, critere, fmt in LIGNES_TABLEAU_2:
        cellules = [_valeur(critere, comp[media, cas, 2048][critere], fmt) for cas in (CHIFFRE, BONNE_CLE, BIT1_INVERSE)]
        lignes.append(f"| {libelle} | " + " | ".join(cellules) + " |")
    return lignes


def main() -> None:
    texte = ["# Tables of the article", "",
             "## Table 1. Production of the shared keys by finite-key BB84 (12 dB, irregular LDPC code)", "",
             *tableau_1(), "", "## Table 2. Similarity with the original medium (2048-bit key)", "", *tableau_2(), ""]
    (chemins.RESULTATS / "tableaux_article.md").write_text("\n".join(texte), encoding="utf-8")
    print("\n".join(texte))


if __name__ == "__main__":
    main()
