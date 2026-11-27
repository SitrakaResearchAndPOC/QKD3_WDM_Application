"""Texte, image, audio et vidéo chiffrés par AES-GCM à clé longue (clés QKD de 512, 1024 et 2048 bits), transmis sur
la liaison WDM de 60 km, puis comparés au média d'origine.

Étapes :
  1. clés QKD partagées (resultats/donnees/cles/, échangées par qkd.echange_cles si absentes) ;
  2. les 12 chiffrés (4 médias × 3 clés) traversent la liaison WDM (canal équivalent au SNR mesuré une fois par
     SSFM) ; le récepteur déchiffre avec SA clé et vérifie l'étiquette GCM -> liaison_wdm.json ;
  3. similarité avec le média d'origine : chiffré, déchiffré avec la bonne clé (après la fibre), déchiffré avec la
     clé dont le bit 1 est inversé -> similarite_reel_chiffre_dechiffre.csv ;
  4. image et audio de la clé de 2048 bits (d'origine, chiffré, bit 1 inversé, reçu) -> medias_transmis.npz ;
  5. vidéo image par image (bits inversés n° 1, N/2 et N) -> video_par_image_<taille>.npz ;
  6. pour chaque bit de chaque clé, déchiffrement avec la clé dont ce bit est inversé -> balayage_<média>.npz.

Programme : scripts/simuler_multimedia.py [--fec aucune] [--nouvelles-cles]
"""
from __future__ import annotations

import csv
import json
import time

import numpy as np

from qkd_wdm import chemins
from qkd_wdm.chiffrement import aes_long as al
from qkd_wdm.multimedia import experiences
from qkd_wdm.multimedia.medias import Media, medias_defaut
from qkd_wdm.optique import canal_wdm as cw
from qkd_wdm.qkd import echange_cles

CODE_CORRECTEUR = "LDPC irrégulier"          # réconciliation de la QKD
PERTE_CANAL_QUANTIQUE_DB = 12.0               # 60 km × 0,2 dB/km
DEBUT = time.perf_counter()


def _json(o):
    return o.item() if isinstance(o, np.generic) else o.tolist() if isinstance(o, np.ndarray) else str(o)


def journal(texte: str) -> None:
    """Affiche un message précédé du temps écoulé."""
    print(f"[{time.perf_counter() - DEBUT:6.0f} s] {texte}", flush=True)


def charger_cles(nouvelles: bool) -> dict:
    """{'key_shared_512': (clé de l'émetteur, clé du récepteur), …} ; échange BB84 si le fichier n'existe pas."""
    if nouvelles or not chemins.CLES_ARTICLE.exists():
        journal(f"Échange de clés BB84 (clé finie, code « {CODE_CORRECTEUR} », {PERTE_CANAL_QUANTIQUE_DB:g} dB)")
        echange_cles.sauver(echange_cles.echanger_cles(CODE_CORRECTEUR, perte_db=PERTE_CANAL_QUANTIQUE_DB,
                                                       journal=journal), chemins.CLES_ARTICLE)
    return echange_cles.charger(chemins.CLES_ARTICLE)


def transmettre(cles: dict, medias: list, p: cw.ParamWDM) -> tuple[dict, dict]:
    """Les 12 chiffrés traversent la liaison WDM. Renvoie ({(type, taille): média reçu}, bilan de la liaison)."""
    envois, morceaux = [], []
    for ka, kb in cles.values():
        for m in medias:
            c = experiences.chiffrer_media(m, ka)                         # émetteur, avec SA clé
            envois.append((m, 8 * len(ka), c, kb))
            morceaux.append(np.unpackbits(np.frombuffer(c, np.uint8)))
    bits = np.concatenate(morceaux)
    journal(f"Liaison WDM : {len(bits)} bits chiffrés, {p.n_canaux} canaux × {p.Rs / 1e9:g} GBd PDM-{p.M}QAM,"
            f" {p.L_km:g} km, {p.P_dBm:g} dBm/canal, FEC {p.fec or 'aucune'}")
    cal = cw.calibrer(p, journal=journal)
    r = cw.transmettre(bits, p, cal["snr_db"], journal=journal)
    bilan = {"ber_pre_fec": r.ber_pre_fec, "ber_post_fec": r.ber_post_fec, "snr_db": r.snr_db, "gmi": cal["gmi"],
             "trames": r.trames, "mots_ldpc_errones": r.trames_ldpc_erronees,
             "param": {k: getattr(p, k) for k in p.__dataclass_fields__}, "calibration_ssfm": cal, "medias": {}}
    recus, pos = {}, 0
    for m, n, c, kb in envois:                                            # même ordre que l'envoi
        nb = 8 * len(c)
        rb = np.packbits(r.bits[pos:pos + nb]).tobytes()
        pos += nb
        erreurs = int(np.sum(np.unpackbits(np.frombuffer(rb, np.uint8)) != np.unpackbits(np.frombuffer(c, np.uint8))))
        recus[m.type, n], ok = experiences.dechiffrer_verifier(m, kb, rb)  # récepteur, avec SA clé
        bilan["medias"][f"{m.type}_{n}"] = {"cle_bits": n, "bits_errones_chiffre": erreurs, "etiquette_valide": ok}
        journal(f"  {m.type:5s}, clé de {n:4d} bits : {erreurs} bits erronés, étiquette GCM"
                f" {'valide' if ok else 'FAUSSE (média rejeté)'}")
    return recus, bilan


def ecrire_similarites(cles: dict, medias: list, recus: dict) -> None:
    """Critères de similarité des 3 cas (chiffré, bonne clé, bit 1 inversé), pour les 3 clés."""
    with open(chemins.SIMILARITES, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter=";")
        w.writerow(experiences.ENTETE_SIMILARITES)
        for ka, _ in cles.values():
            n = 8 * len(ka)
            for m in medias:
                c = experiences.chiffrer_media(m, ka)
                inverse, _ = experiences.dechiffrer_verifier(m, al.inverser_bit(ka, 0), c)
                cas = ((experiences.CHIFFRE, experiences.vue_chiffre(m, c)), (experiences.BONNE_CLE, recus[m.type, n]),
                       (experiences.BIT1_INVERSE, inverse))
                for nom_cas, autre in cas:
                    for k, v in experiences.criteres_similarite(m, autre).items():
                        w.writerow([m.type, nom_cas, n, k, f"{v:.6g}"])


def ecrire_medias_transmis(cles: dict, image: Media, audio: Media, recus: dict) -> None:
    """Image et audio (clé de 2048 bits) d'origine, chiffrés, déchiffrés avec le bit 1 inversé, reçus après la
    fibre."""
    ka = cles["key_shared_2048"][0]
    out = {"fs": audio.fs}
    for m, champ in ((image, "image"), (audio, "audio")):
        c = experiences.chiffrer_media(m, ka)
        out[f"{m.type}_reel"] = m.donnees[champ]
        out[f"{m.type}_chiffre"] = experiences.vue_chiffre(m, c).donnees[champ]
        out[f"{m.type}_faux"] = experiences.dechiffrer_verifier(m, al.inverser_bit(ka, 0), c)[0].donnees[champ]
        out[f"{m.type}_recu"] = recus[m.type, 2048].donnees[champ]
    np.savez_compressed(chemins.MULTIMEDIA / "medias_transmis.npz", **out)


def sequences_video(cles: dict, video: Media) -> None:
    """Critères par image de la vidéo déchiffrée avec les clés dont le bit n° 1, N/2 ou N est inversé."""
    for ka, _ in cles.values():
        n = 8 * len(ka)
        c = experiences.chiffrer_media(video, ka)
        courbes = {}
        for b in (0, n // 2 - 1, n - 1):
            inverse, _ = experiences.dechiffrer_verifier(video, al.inverser_bit(ka, b), c)
            courbes[f"bit {b + 1} inversé"] = experiences.video_par_image(video, inverse)
        np.savez_compressed(chemins.MULTIMEDIA / f"video_par_image_{n}.npz",
                            **{f"{nom}|{k}": v for nom, d in courbes.items() for k, v in d.items()})


def balayer(cles: dict, medias: list) -> None:
    """Similarité pour chaque clé dont un bit est inversé, et validité de l'étiquette GCM."""
    for m in medias:
        if m.type not in experiences.CRITERES_BALAYAGE:
            continue
        res = {}
        for ka, _ in cles.values():
            n = 8 * len(ka)
            res[n] = experiences.balayage_bit_inverse(m, ka)
            journal(f"Balayage {m.type}, clé de {n} bits : "
                    + ", ".join(f"{k} moyen {np.mean(res[n][k]):.4f}" for k in experiences.CRITERES_BALAYAGE[m.type][:2]))
        np.savez_compressed(chemins.MULTIMEDIA / f"balayage_{m.type}.npz",
                            **{f"{n}_GCM_{k}": v for n, r in res.items() for k, v in r.items()})


def executer(nouvelles_cles: bool = False, fec: str | None = "4/5") -> None:
    """Calcul multimédia complet ; les données sont écrites dans resultats/donnees/multimedia/."""
    chemins.MULTIMEDIA.mkdir(parents=True, exist_ok=True)
    cles = charger_cles(nouvelles_cles)
    for nom, (ka, kb) in cles.items():
        journal(f"{nom} : clés identiques {ka == kb}, AES-GCM à {al.nombre_tours(al.NB, len(ka) // 4)} tours")
    _, image, audio, video = liste = medias_defaut()

    recus, bilan = transmettre(cles, liste, cw.ParamWDM(fec=fec))
    chemins.LIAISON_WDM.write_text(json.dumps(bilan, indent=1, ensure_ascii=False, default=_json), encoding="utf-8")
    journal("Similarités (chiffré, bonne clé après la fibre, bit 1 inversé)")
    ecrire_similarites(cles, liste, recus)
    ecrire_medias_transmis(cles, image, audio, recus)
    journal("Vidéo image par image")
    sequences_video(cles, video)
    balayer(cles, liste)
    journal(f"Terminé — résultats dans {chemins.MULTIMEDIA}")
