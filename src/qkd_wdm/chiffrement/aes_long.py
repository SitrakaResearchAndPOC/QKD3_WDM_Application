"""AES MODIFIÉ pour les clés longues : Rijndael généralisé aux clés de 128 à 2048 bits, bloc de 128 bits (GCM).

AES (FIPS-197) = Rijndael avec un bloc de 128 bits (Nb = 4 mots) et une clé de 128/192/256 bits (Nk = 4/6/8). On
l'étend ici aux clés de 512, 1024 et 2048 bits partagées par la QKD (Nk = 16, 32, 64 mots de 32 bits), en gardant
EXACTEMENT les règles de Rijndael :

  nombre de tours   Nr = max(Nb, Nk) + 6        (AES-256 : 14 ; clé 512 : 22 ; 1024 : 38 ; 2048 : 70)
  expansion de clé  w[i] = w[i−Nk] ⊕ t,  t = SubWord(RotWord(w[i−1])) ⊕ Rcon[i/Nk]  si i ≡ 0 (mod Nk)
                                         t = SubWord(w[i−1])                         si Nk > 6 et i ≡ 4 (mod Nk)
                                         t = w[i−1]                                  sinon
                    Rcon[j] = x^(j−1) dans GF(2^8) (la suite continue au-delà de 10 si nécessaire)
  tour              SubBytes, ShiftRows, MixColumns (sauf au dernier tour), AddRoundKey
  ⇒ tous les bits de la clé longue entrent dans les clés de tour (aucun hachage, aucune troncature).

Validation (tests/test_aes_long.py) : avec une clé de 128/192/256 bits, le chiffrement est IDENTIQUE à l'AES de la
bibliothèque `cryptography` (vecteurs FIPS-197 et tirages aléatoires). Les clés > 256 bits ne sont PAS normalisées
(pas d'analyse de sécurité publiée) : extension de recherche, la sécurité calculatoire visée restant ≥ celle
d'AES-256.

MODE UNIQUE : AES-GCM (NIST SP 800-38D) — chiffrement authentifié, nonce de 96 bits, étiquette de 128 bits ; GCM
n'utilise que le chiffrement de blocs (le déchiffrement réapplique le même flux de clé). Calcul vectorisé (numpy).
"""
from __future__ import annotations

import hmac

import numpy as np

NB = 4                                                    # mots de 32 bits par bloc (bloc de 128 bits)
TAILLE_BLOC = 4 * NB                                      # octets


# ------------------------------------------------------------------ GF(2^8), boîte S
def _xtime(a: int) -> int:
    a <<= 1
    return (a ^ 0x11B) & 0xFF if a & 0x100 else a


def _mul(a: int, b: int) -> int:
    r = 0
    while b:
        if b & 1:
            r ^= a
        a, b = _xtime(a), b >> 1
    return r


def _sbox() -> np.ndarray:
    inv = [0] * 256
    for a in range(1, 256):
        for b in range(1, 256):
            if _mul(a, b) == 1:
                inv[a] = b
                break
    s = np.zeros(256, dtype=np.uint8)
    for a in range(256):
        x, y = inv[a], inv[a]
        for _ in range(4):
            x = ((x << 1) | (x >> 7)) & 0xFF
            y ^= x
        s[a] = y ^ 0x63
    return s


SBOX = _sbox()
MUL = {k: np.array([_mul(a, k) for a in range(256)], dtype=np.uint8) for k in (2, 3)}


def nombre_tours(nb: int, nk: int) -> int:
    """Nombre de tours de Rijndael : Nr = max(Nb, Nk) + 6."""
    return max(nb, nk) + 6


def _rcon(n: int) -> list[int]:
    r, x = [0], 1
    for _ in range(n):
        r.append(x)
        x = _xtime(x)
    return r


def expansion_cle(cle: bytes) -> np.ndarray:
    """Clés de tour, tableau (Nr + 1, 4, Nb) d'octets (ligne r, colonne c), comme l'état."""
    if len(cle) % 4 or len(cle) < 16:
        raise ValueError("clé : multiple de 32 bits, au moins 128 bits")
    nk = len(cle) // 4
    nr = nombre_tours(NB, nk)
    total = NB * (nr + 1)
    rcon = _rcon(total // nk + 1)
    w = [list(cle[4 * i:4 * i + 4]) for i in range(nk)]
    for i in range(nk, total):
        t = list(w[i - 1])
        if i % nk == 0:
            t = [int(SBOX[b]) for b in t[1:] + t[:1]]
            t[0] ^= rcon[i // nk]
        elif nk > 6 and i % nk == 4:
            t = [int(SBOX[b]) for b in t]
        w.append([a ^ b for a, b in zip(w[i - nk], t)])
    w = np.array(w, dtype=np.uint8).reshape(nr + 1, NB, 4)
    return np.ascontiguousarray(w.transpose(0, 2, 1))


# ------------------------------------------------------------------ tours par tables T
def _table(coefs, s) -> np.ndarray:
    """Table T : octet x -> colonne (c0·s[x], c1·s[x], c2·s[x], c3·s[x]) en mot de 32 bits (ligne 0 = poids fort)."""
    cols = [s if c == 1 else MUL[c][s] for c in coefs]
    return ((cols[0].astype(np.uint32) << 24) | (cols[1].astype(np.uint32) << 16)
            | (cols[2].astype(np.uint32) << 8) | cols[3].astype(np.uint32))


# Implantation par tables T (SubBytes + ShiftRows + MixColumns en 4 lectures de table par colonne), la forme
# rapide classique d'AES ; vérifiée contre `cryptography` et contre les tours octet par octet (tests).
TE = [_table(np.roll((2, 1, 1, 3), r), SBOX) for r in range(4)]
DEC_OCTET = (24, 16, 8, 0)
SHIFT_ROWS = np.array([[(c + r) % NB for c in range(NB)] for r in range(4)])     # ligne r décalée de r


def _mots(etat_rk: np.ndarray) -> np.ndarray:
    """(…, 4, Nb) octets -> (…, Nb) mots de 32 bits (ligne 0 en poids fort)."""
    e = etat_rk.astype(np.uint32)
    return (e[..., 0, :] << 24) | (e[..., 1, :] << 16) | (e[..., 2, :] << 8) | e[..., 3, :]


class AESLong:
    """Rijndael à bloc de 128 bits ; `cle` : 16 à 256 octets (multiple de 4)."""

    def __init__(self, cle: bytes):
        self.rk = expansion_cle(bytes(cle))
        self.nr = self.rk.shape[0] - 1
        self._rkw = _mots(self.rk)                                        # (Nr + 1, Nb)

    def chiffrer_blocs(self, blocs: np.ndarray) -> np.ndarray:
        """Blocs (B, 16) d'octets chiffrés."""
        w = np.ascontiguousarray(blocs, dtype=np.uint8).view(">u4").astype(np.uint32) ^ self._rkw[0]
        for t in range(1, self.nr):
            o = [(w >> DEC_OCTET[r])[:, SHIFT_ROWS[r]] & 0xFF for r in range(4)]
            w = TE[0][o[0]] ^ TE[1][o[1]] ^ TE[2][o[2]] ^ TE[3][o[3]] ^ self._rkw[t]
        o = [SBOX[(w >> DEC_OCTET[r])[:, SHIFT_ROWS[r]] & 0xFF].astype(np.uint32) for r in range(4)]
        w = ((o[0] << 24) | (o[1] << 16) | (o[2] << 8) | o[3]) ^ self._rkw[self.nr]
        return np.ascontiguousarray(w, dtype=">u4").view(np.uint8).reshape(-1, TAILLE_BLOC)


# ------------------------------------------------------------------ GCM (NIST SP 800-38D)
# GCM est défini pour un bloc de 128 bits (GHASH dans GF(2^128)) : on l'applique à l'AES modifié avec un bloc
# de 128 bits et la clé longue (Nb = 4, Nk = 16/32/64, Nr = Nk + 6). Nonce de 96 bits, étiquette de 128 bits.
# Pour les clés de 128/192/256 bits, identique à AESGCM de `cryptography` (tests).
_R = 0xE1 << 120


def _tables_ghash(h: int) -> list[list[int]]:
    """Tables de Shoup (16 × 256) : produit X·H = XOR des T[j][octet j de X]."""
    v = [h]
    for _ in range(127):                                  # V_{i+1} = V_i · x (décalage réfléchi de GCM)
        x = v[-1]
        v.append((x >> 1) ^ _R if x & 1 else x >> 1)
    tables = []
    for j in range(16):
        t = [0] * 256
        for b in range(1, 256):
            k = 7 - (b.bit_length() - 1)                   # bit de poids fort de b -> V_{8j + k}
            t[b] = t[b ^ (1 << (7 - k))] ^ v[8 * j + k]
        tables.append(t)
    return tables


def _ghash(tables, donnees: bytes) -> int:
    y = 0
    for i in range(0, len(donnees), 16):
        x = y ^ int.from_bytes(donnees[i:i + 16], "big")
        b = x.to_bytes(16, "big")
        y = 0
        for j in range(16):
            y ^= tables[j][b[j]]
    return y


def _gcm_flux(c: AESLong, j0: bytes, n_octets: int) -> np.ndarray:
    """Flux de clé : E(inc32(J0)), E(inc32²(J0)), … (compteur 32 bits gros-boutiste modulo 2^32)."""
    n = -(-n_octets // 16)
    blocs = np.tile(np.frombuffer(j0, np.uint8), (n, 1))
    cpt = (int.from_bytes(j0[12:], "big") + 1 + np.arange(n, dtype=np.uint64)) % (1 << 32)
    blocs[:, 12:] = cpt.astype(">u4").view(np.uint8).reshape(n, 4)
    return c.chiffrer_blocs(blocs).reshape(-1)[:n_octets]


def _gcm_etiquette(c: AESLong, j0: bytes, chiffre: bytes, aad: bytes) -> bytes:
    h = int.from_bytes(c.chiffrer_blocs(np.zeros((1, 16), np.uint8)).tobytes(), "big")
    pad = lambda b: b + bytes(-len(b) % 16)                # noqa: E731
    s = _ghash(_tables_ghash(h), pad(aad) + pad(chiffre) + (8 * len(aad)).to_bytes(8, "big")
               + (8 * len(chiffre)).to_bytes(8, "big"))
    ej0 = int.from_bytes(c.chiffrer_blocs(np.frombuffer(j0, np.uint8)[None]).tobytes(), "big")
    return (s ^ ej0).to_bytes(16, "big")


TAILLE_NONCE = 12                                          # octets (96 bits)


def gcm_chiffrer(cle: bytes, nonce: bytes, clair: bytes, aad: bytes = b"") -> bytes:
    """Chiffré ‖ étiquette (16 octets). nonce : 12 octets, public, JAMAIS réutilisé avec la même clé."""
    if len(nonce) != TAILLE_NONCE:
        raise ValueError("nonce GCM de 96 bits")
    c = AESLong(cle)
    j0 = nonce + b"\x00\x00\x00\x01"
    chiffre = (np.frombuffer(bytes(clair), np.uint8) ^ _gcm_flux(c, j0, len(clair))).tobytes()
    return chiffre + _gcm_etiquette(c, j0, chiffre, aad)


def gcm_dechiffrer(cle: bytes, nonce: bytes, chiffre_etiquette: bytes, aad: bytes = b"") -> tuple[bytes, bool]:
    """(clair, authentique). Un vrai récepteur REJETTE le clair si authentique est faux ; on le renvoie quand
    même pour mesurer ce qu'une mauvaise clé ou un chiffré altéré produirait."""
    c = AESLong(cle)
    j0 = nonce + b"\x00\x00\x00\x01"
    chiffre, etiquette = chiffre_etiquette[:-16], chiffre_etiquette[-16:]
    clair = (np.frombuffer(bytes(chiffre), np.uint8) ^ _gcm_flux(c, j0, len(chiffre))).tobytes()
    return clair, hmac.compare_digest(_gcm_etiquette(c, j0, chiffre, aad), etiquette)


def inverser_bit(cle: bytes, i: int) -> bytes:
    """Clé dont le bit n° i est inversé (i = 0 : bit de poids fort du premier octet)."""
    b = bytearray(cle)
    b[i // 8] ^= 0x80 >> (i % 8)
    return bytes(b)
