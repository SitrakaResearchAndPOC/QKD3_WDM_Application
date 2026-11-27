"""Clés partagées par QKD (BB84, analyse de clé finie de Tomamichel et al. 2012) : 512, 1024 et 2048 bits.

L'échange réutilise TEL QUEL le post-traitement du projet « codes correcteurs et clé finie »
(SRC/qkdy_src_skr_version2/src : cle_finale.py, amplification.py) :
  1. prédiction de la plus petite clé tamisée n (et de la fraction sacrifiée) telle que la longueur sûre ℓ dépasse la
     cible, avec l'efficacité MESURÉE du code correcteur à cette taille ;
  2. clés tamisées de l'émetteur et du récepteur (canal binaire symétrique au QBER du canal) ;
  3. estimation du QBER sur l'échantillon sacrifié, réconciliation, vérification par hachage, amplification de
     Toeplitz vers la taille cible ; les deux clés doivent être identiques (sinon : nouvel essai).

Les clés de l'article sont fournies dans resultats/donnees/cles/ : ce projet n'est nécessaire que pour en échanger de nouvelles
(chemin modifiable par la variable d'environnement QKD_CLE_FINIE_SRC).
"""
from __future__ import annotations

import json
import os
import pathlib
import sys

from qkd_wdm import chemins

CODES = ("Cascade", "Winnow", "LDPC irrégulier", "Polaire SCL (L = 8)")
TAILLES = (512, 1024, 2048)
PROJET_CLE_FINIE = pathlib.Path(os.environ.get("QKD_CLE_FINIE_SRC",
                                               chemins.RACINE.parent / "qkdy_src_skr_version2" / "src"))


def _modules_cle_finie():
    """Modules du projet de clé finie (ajoutés APRÈS les nôtres dans sys.path : figures.py existe aussi là-bas)."""
    if not PROJET_CLE_FINIE.exists():
        raise FileNotFoundError(f"projet de clé finie introuvable : {PROJET_CLE_FINIE} (variable QKD_CLE_FINIE_SRC)")
    sys.path.append(str(PROJET_CLE_FINIE))
    import amplification
    import cle_finale
    import codes_finaux
    import croisement
    import modele_skr
    import reconciliation_verifiee
    return amplification, cle_finale, codes_finaux, croisement, modele_skr, reconciliation_verifiee


def plan(code: str, qber: float, cible: int):
    """(n tamisés, fraction sacrifiée) : prédiction et efficacité mesurée f(n) itérées jusqu'à convergence."""
    _, cf, _, cr, _, _ = _modules_cle_finie()
    cache = {cr.mc.migrer_cle(k): v
             for k, v in json.loads((cr.DOSSIER / "croisement.json").read_text(encoding="utf-8")).items()}
    q_mesures = sorted({float(k.split("|")[2]) for k in cache if k.startswith(code + "|")})
    q_f = min(q_mesures, key=lambda q: abs(q - qber))       # efficacité mesurée au QBER disponible le plus proche
    n0, p = 2**14, None
    for _ in range(4):
        p = cf.prediction(cf.f_mesure(cache, code, n0, q_f), qber, cible)
        if p is None or p[0] == n0:
            break
        n0 = p[0]
    return p


def echanger_cle(code: str, cible: int, *, perte_db: float = 12.0, graine: int = 0, essais_max: int = 6,
                 journal=print) -> dict:
    """Une clé partagée de `cible` bits."""
    am, _, codes_finaux, _, ms, rv = _modules_cle_finie()
    qber = ms.qber_bb84(perte_db)
    n, frac = plan(code, qber, cible)
    for essai in range(essais_max):
        g = 1000 * graine + 100 * essai + cible
        emetteur, recepteur = rv.cles_canal(n, qber, graine=g)
        r = am.distiller(emetteur, recepteur, codes_finaux.REGISTRE[code], cible, fraction_echantillon=frac, graine=g)
        journal(f"  {code} · {cible} bits · essai {essai + 1} : n = {n} tamisés ({frac:.0%} sacrifiés),"
                f" QBER estimé {r['qber_estime']:.2%}, {r['statut']}")
        if r["statut"] == "ok" and r["identiques"]:
            return {"code": code, "cible": cible, "perte_db": perte_db, "qber_canal": qber, "n_tamise": n,
                    "fraction_sacrifiee": frac, "k_sacrifies": r["k_sacrifies"], "qber_estime": r["qber_estime"],
                    "fuite_ec": r["fuite_ec"], "longueur_max": r["longueur_max"], "essais": essai + 1,
                    "cle_alice": r["cle_alice"], "cle_bob": r["cle_bob"]}
    raise RuntimeError(f"{code} : aucune clé de {cible} bits identique après {essais_max} essais")


def echanger_cles(code: str = "LDPC irrégulier", perte_db: float = 12.0, graine: int = 0, journal=print) -> dict:
    """{'key_shared_512': {...}, 'key_shared_1024': {...}, 'key_shared_2048': {...}}."""
    if code not in CODES:
        raise ValueError(f"code au choix parmi {CODES}")
    return {f"key_shared_{t}": echanger_cle(code, t, perte_db=perte_db, graine=graine, journal=journal) for t in TAILLES}


def _hex(bits) -> str:
    return bytes(int("".join(map(str, bits[i:i + 8])), 2) for i in range(0, len(bits), 8)).hex()


def sauver(cles: dict, chemin: pathlib.Path) -> None:
    """Clés (en hexadécimal) et bilan de l'échange. Les champs cle_alice / cle_bob gardent le format d'origine :
    clé de l'émetteur / clé du récepteur."""
    chemin.parent.mkdir(parents=True, exist_ok=True)
    sortie = {}
    for nom, c in cles.items():
        d = {k: v for k, v in c.items() if k not in ("cle_alice", "cle_bob")}
        d["cle_alice_hex"], d["cle_bob_hex"] = _hex(c["cle_alice"]), _hex(c["cle_bob"])
        sortie[nom] = d
    chemin.write_text(json.dumps(sortie, indent=1, ensure_ascii=False), encoding="utf-8")


def charger(chemin: pathlib.Path) -> dict:
    """{'key_shared_512': (octets de l'émetteur, octets du récepteur), ...}."""
    d = json.loads(chemin.read_text(encoding="utf-8"))
    return {nom: (bytes.fromhex(c["cle_alice_hex"]), bytes.fromhex(c["cle_bob_hex"])) for nom, c in d.items()}
