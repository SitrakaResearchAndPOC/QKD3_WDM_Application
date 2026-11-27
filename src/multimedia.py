"""Texte, image, audio et vidéo chiffrés par AES-GCM à clé longue (clés QKD de 512, 1024 et 2048 bits), transmis sur
la liaison WDM de 60 km, puis comparés au média d'origine.

Étapes :
  1. clés QKD partagées (resultats/cles/, échangées par cles_qkd.py si absentes) ;
  2. les 12 chiffrés (4 médias × 3 clés) traversent la liaison WDM (canal équivalent calibré par SSFM) ; le
     récepteur déchiffre avec SA clé et vérifie l'étiquette GCM ;
  3. similarité avec le média d'origine : chiffré, déchiffré avec la bonne clé (après la fibre), déchiffré avec la
     clé dont le bit 1 est inversé ;
  4. balayage : pour chaque bit de chaque clé, déchiffrement avec la clé dont ce bit est inversé ;
  5. vidéo image par image (bits inversés n° 1, N/2 et N) ;
  6. image et audio de la clé de 2048 bits (d'origine, chiffré, bit 1 inversé, reçu) pour les figures 10 à 13.

Usage : python src/multimedia.py [--pas 16] [--fec 4/5|aucune] [--fibre calibree|complete]
Durée : environ 35 min (le balayage des 3 × 3 584 clés domine) ; le décodage LDPC d'OptiCommPy demande ≈ 7 Go de
mémoire libre.
"""
from __future__ import annotations

import argparse
import csv
import json
import time

import numpy as np

import aes_long as al
import canal_wdm as cw
import chemins
import cles_qkd
import experiences as X
import medias as M

CHIFFRE, BONNE_CLE, BIT1_INVERSE = ("chiffré AES-GCM", "déchiffré, bonne clé (reçu après la fibre)",
                                    "déchiffré, bit 1 de la clé inversé (rejeté par GCM)")
CAS = (CHIFFRE, BONNE_CLE, BIT1_INVERSE)
DEBUT = time.perf_counter()


def _json(o):
    return o.item() if isinstance(o, np.generic) else o.tolist() if isinstance(o, np.ndarray) else str(o)


def journal(texte: str) -> None:
    print(f"[{time.perf_counter() - DEBUT:6.0f} s] {texte}", flush=True)


def charger_cles(code: str, perte_db: float, nouvelles: bool) -> dict:
    """{'key_shared_512': (clé de l'émetteur, clé du récepteur), …} ; échange BB84 si le fichier n'existe pas."""
    fichier = chemins.CLES / f"cles_{code.split(' ')[0]}_{perte_db:g}dB.json"
    if nouvelles or not fichier.exists():
        journal(f"Échange de clés BB84 (clé finie, code « {code} », {perte_db:g} dB)")
        cles_qkd.sauver(cles_qkd.echanger_cles(code, perte_db=perte_db, journal=journal), fichier)
    return cles_qkd.charger(fichier)


def transmettre(cles: dict, medias: list, p: cw.ParamWDM, mode_fibre: str) -> tuple[dict, dict]:
    """Les 12 chiffrés traversent la liaison WDM. Renvoie ({(type, taille): (média reçu, étiquette valide)}, bilan)."""
    envois, morceaux = [], []
    for ka, kb in cles.values():
        for m in medias:
            c = X.chiffrer_media(m, ka)                                   # émetteur, avec SA clé
            envois.append((m, 8 * len(ka), c, kb))
            morceaux.append(np.unpackbits(np.frombuffer(c, np.uint8)))
    bits = np.concatenate(morceaux)
    journal(f"Liaison WDM : {len(bits)} bits chiffrés, {p.n_canaux} canaux × {p.Rs / 1e9:g} GBd PDM-{p.M}QAM,"
            f" {p.L_km:g} km, {p.P_dBm:g} dBm/canal, FEC {p.fec or 'aucune'}")
    if mode_fibre == "calibree":
        cal = cw.calibrer(p, journal=journal)
        r = cw.transmettre(bits, p, journal=journal, canal="equivalent", snr_db=cal["snr_db"])
        r.gmi = cal["gmi"]
    else:
        cal = None
        r = cw.transmettre(bits, p, journal=journal)
    bilan = {"ber_pre_fec": r.ber_pre_fec, "ber_post_fec": r.ber_post_fec, "snr_db": r.snr_db, "gmi": r.gmi,
             "trames": r.trames, "mots_ldpc_errones": r.trames_ldpc_erronees,
             "param": {k: getattr(p, k) for k in p.__dataclass_fields__}, "fibre": mode_fibre,
             "calibration_ssfm": cal, "medias": {}}
    recus, pos = {}, 0
    for m, n, c, kb in envois:                                            # même ordre que l'envoi
        nb = 8 * len(c)
        rb = np.packbits(r.bits[pos:pos + nb]).tobytes()
        pos += nb
        erreurs = int(np.sum(np.unpackbits(np.frombuffer(rb, np.uint8)) != np.unpackbits(np.frombuffer(c, np.uint8))))
        recu, ok = X.dechiffrer_verifier(m, kb, rb)                       # récepteur, avec SA clé
        recus[m.type, n] = (recu, ok)
        bilan["medias"][f"{m.type}_{n}"] = {"cle_bits": n, "bits_errones_chiffre": erreurs, "etiquette_valide": ok,
                                            **X.similarite_complete(m, recu)}
        journal(f"  {m.type:5s}, clé de {n:4d} bits : {erreurs} bits erronés, étiquette GCM"
                f" {'valide' if ok else 'FAUSSE (média rejeté)'}")
    return recus, bilan


def ecrire_similarites(cles: dict, medias: list, recus: dict) -> None:
    """similarite_reel_chiffre_dechiffre.csv : tous les critères, pour les 3 cas et les 3 clés."""
    with open(chemins.MULTIMEDIA / "similarite_reel_chiffre_dechiffre.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter=";")
        w.writerow(["média", "comparaison avec le média réel", "clé (bits)", "critère", "valeur"])
        for ka, _ in cles.values():
            n = 8 * len(ka)
            for m in medias:
                c = X.chiffrer_media(m, ka)
                inverse, _ = X.dechiffrer_verifier(m, al.inverser_bit(ka, 0), c)
                for cas, autre in ((CHIFFRE, X.vue_chiffre(m, c)), (BONNE_CLE, recus[m.type, n][0]),
                                   (BIT1_INVERSE, inverse)):
                    for k, v in X.similarite_complete(m, autre).items():
                        w.writerow([m.type, cas, n, k, f"{v:.6g}"])


def balayer(cles: dict, medias: list, pas: int) -> None:
    """balayage_<média>.npz : similarité pour chaque clé dont un bit est inversé."""
    for m in medias:
        if m.type == "video":
            continue
        res = {}
        for ka, _ in cles.values():
            n = 8 * len(ka)
            res[n] = X.balayage_bit_inverse(m, ka, pas)
            journal(f"Balayage {m.type}, clé de {n} bits : "
                    + ", ".join(f"{k} moyen {np.mean(res[n][k]):.4f}" for k in X.CRITERES_BALAYAGE[m.type][:2]))
        np.savez_compressed(chemins.MULTIMEDIA / f"balayage_{m.type}.npz",
                            **{f"{n}_GCM_{k}": v for n, r in res.items() for k, v in r.items()})
        rejet = 1 - np.mean(np.concatenate([r["etiquette_valide"] for r in res.values()]))
        journal(f"  étiquette GCM rejetée pour {rejet:.2%} des clés dont un bit est inversé")


def sequences_video(cles: dict, video: M.Media, recus: dict) -> None:
    """video_par_image_<taille>.npz : critères par image pour les bits inversés n° 1, N/2 et N, et la bonne clé."""
    for ka, _ in cles.values():
        n = 8 * len(ka)
        c = X.chiffrer_media(video, ka)
        courbes = {}
        for b in (0, n // 2 - 1, n - 1):
            inverse, _ = X.dechiffrer_verifier(video, al.inverser_bit(ka, b), c)
            courbes[f"bit {b + 1} inversé"] = X.video_par_image(video, inverse)
        courbes["bonne clé, après la fibre"] = X.video_par_image(video, recus["video", n][0])
        np.savez_compressed(chemins.MULTIMEDIA / f"video_par_image_{n}.npz",
                            **{f"{nom}|{k}": v for nom, d in courbes.items() for k, v in d.items()})


def ecrire_medias_transmis(cles: dict, image: M.Media, audio: M.Media, recus: dict) -> None:
    """medias_transmis.npz : image et audio (clé de 2048 bits) d'origine, chiffrés, déchiffrés avec le bit 1
    inversé, reçus après la fibre."""
    ka = cles["key_shared_2048"][0]
    out = {"fs": audio.fs}
    for m, champ in ((image, "image"), (audio, "audio")):
        c = X.chiffrer_media(m, ka)
        recu, ok = recus[m.type, 2048]
        out[f"{m.type}_reel"] = m.donnees[champ]
        out[f"{m.type}_chiffre"] = X.vue_chiffre(m, c).donnees[champ]
        out[f"{m.type}_faux"] = X.dechiffrer_verifier(m, al.inverser_bit(ka, 0), c)[0].donnees[champ]
        out[f"{m.type}_recu"] = recu.donnees[champ]
        out[f"{m.type}_valide"] = ok
    np.savez_compressed(chemins.MULTIMEDIA / "medias_transmis.npz", **out)


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--code", default="LDPC irrégulier", choices=cles_qkd.CODES, help="code correcteur de la QKD")
    a.add_argument("--perte", type=float, default=12.0, help="pertes du canal quantique (dB) ; 12 dB = 60 km")
    a.add_argument("--nouvelles-cles", action="store_true", help="refaire l'échange de clés")
    a.add_argument("--pas", type=int, default=1, help="balayage : un bit de clé sur `pas`")
    a.add_argument("--fibre", default="calibree", choices=("calibree", "complete"),
                   help="calibree : canal équivalent au SNR mesuré une fois par SSFM ; complete : SSFM à chaque trame")
    a.add_argument("--fec", default="4/5", help="LDPC DVB-S2 3/4, 4/5, 5/6 ou « aucune »")
    a.add_argument("--P", type=float, default=-2.0, help="puissance par canal WDM (dBm)")
    a.add_argument("--L", type=float, default=60.0, help="longueur de la liaison WDM (km, 70 au plus)")
    a = a.parse_args()
    chemins.MULTIMEDIA.mkdir(parents=True, exist_ok=True)

    cles = charger_cles(a.code, a.perte, a.nouvelles_cles)
    for nom, (ka, kb) in cles.items():
        journal(f"{nom} : clés identiques {ka == kb}, AES-GCM à {al.nombre_tours(4, len(ka) // 4)} tours")
    _, image, audio, video = medias = M.medias_defaut()

    p = cw.ParamWDM(fec=None if a.fec == "aucune" else a.fec, P_dBm=a.P, L_km=a.L)
    recus, bilan = transmettre(cles, medias, p, a.fibre)
    (chemins.MULTIMEDIA / "liaison_wdm.json").write_text(
        json.dumps(bilan, indent=1, ensure_ascii=False, default=_json), encoding="utf-8")
    journal("Similarités (chiffré, bonne clé après la fibre, bit 1 inversé)")
    ecrire_similarites(cles, medias, recus)
    ecrire_medias_transmis(cles, image, audio, recus)
    journal("Vidéo image par image")
    sequences_video(cles, video, recus)
    balayer(cles, medias, a.pas)
    journal(f"Terminé — résultats dans {chemins.MULTIMEDIA}")


if __name__ == "__main__":
    main()
