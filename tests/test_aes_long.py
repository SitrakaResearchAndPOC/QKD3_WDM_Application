"""AES modifié (GCM) : identique à l'AES / AES-GCM standard pour les clés normalisées ; pour les clés longues (512,
1024, 2048 bits) : réversible, authentifié et à effet d'avalanche."""
import os

import numpy as np
import pytest
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

from qkd_wdm.chiffrement import aes_long as al


def test_vecteur_fips197_aes256():
    # FIPS-197, annexe C.3
    cle = bytes(range(32))
    clair = bytes.fromhex("00112233445566778899aabbccddeeff")
    attendu = "8ea2b7ca516745bfeafc49904b496089"
    assert al.AESLong(cle).chiffrer_blocs(np.frombuffer(clair, np.uint8)[None]).tobytes().hex() == attendu


@pytest.mark.parametrize("octets", [16, 24, 32])
def test_chiffrement_par_bloc_identique_a_cryptography(octets):
    rng = np.random.default_rng(octets)
    cle = rng.integers(0, 256, octets, dtype=np.uint8).tobytes()
    clair = rng.integers(0, 256, 16 * 64, dtype=np.uint8).tobytes()
    ref = Cipher(algorithms.AES(cle), modes.ECB()).encryptor().update(clair)      # blocs bruts de référence
    assert al.AESLong(cle).chiffrer_blocs(np.frombuffer(clair, np.uint8).reshape(-1, 16)).tobytes() == ref


@pytest.mark.parametrize("cle_bits", [256, 512, 1024, 2048])
def test_aller_retour_gcm(cle_bits):
    cle = os.urandom(cle_bits // 8)
    clair = os.urandom(1000)
    nonce = os.urandom(al.TAILLE_NONCE)
    assert al.gcm_dechiffrer(cle, nonce, al.gcm_chiffrer(cle, nonce, clair)) == (clair, True)


def test_nonce_de_96_bits_obligatoire():
    with pytest.raises(ValueError):
        al.gcm_chiffrer(os.urandom(32), os.urandom(16), b"abc")


@pytest.mark.parametrize("cle_bits", [512, 1024, 2048])
def test_nombre_de_tours_et_tous_les_bits_utilises(cle_bits):
    cle = os.urandom(cle_bits // 8)
    c = al.AESLong(cle)
    assert c.nr == cle_bits // 32 + 6
    bloc = np.zeros((1, 16), np.uint8)
    ref = c.chiffrer_blocs(bloc)
    for i in (0, cle_bits // 2, cle_bits - 1):      # premier, milieu, dernier bit de la clé
        autre = al.AESLong(al.inverser_bit(cle, i)).chiffrer_blocs(bloc)
        diff = np.unpackbits(ref ^ autre).mean()
        assert 0.35 < diff < 0.65                    # avalanche : ≈ 50 % des bits changent


def _chiffrer_octet_par_octet(c: al.AESLong, blocs: np.ndarray) -> np.ndarray:
    """Référence lisible des tours (SubBytes, ShiftRows, MixColumns, AddRoundKey), sans tables T."""
    m2, m3 = (np.array([al._mul(a, k) for a in range(256)], np.uint8) for k in (2, 3))
    e = np.ascontiguousarray(blocs.reshape(-1, al.NB, 4).transpose(0, 2, 1)) ^ c.rk[0]
    for t in range(1, c.nr + 1):
        e = np.take_along_axis(al.SBOX[e], np.broadcast_to(al.SHIFT_ROWS, e.shape), axis=2)
        if t < c.nr:
            a0, a1, a2, a3 = e[:, 0], e[:, 1], e[:, 2], e[:, 3]
            e = np.stack([m2[a0] ^ m3[a1] ^ a2 ^ a3, a0 ^ m2[a1] ^ m3[a2] ^ a3,
                          a0 ^ a1 ^ m2[a2] ^ m3[a3], m3[a0] ^ a1 ^ a2 ^ m2[a3]], axis=1)
        e ^= c.rk[t]
    return np.ascontiguousarray(e.transpose(0, 2, 1)).reshape(e.shape[0], -1)


@pytest.mark.parametrize("cle_bits", [128, 256, 512, 1024, 2048])
def test_tables_T_identiques_aux_tours_octet_par_octet(cle_bits):
    c = al.AESLong(os.urandom(cle_bits // 8))
    x = np.frombuffer(os.urandom(50 * al.TAILLE_BLOC), np.uint8).reshape(50, -1)
    assert np.array_equal(c.chiffrer_blocs(x), _chiffrer_octet_par_octet(c, x))


@pytest.mark.parametrize("octets", [16, 24, 32])
@pytest.mark.parametrize("taille", [0, 1, 15, 16, 17, 1000])
def test_gcm_identique_a_cryptography(octets, taille):
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    cle, nonce, clair, aad = os.urandom(octets), os.urandom(12), os.urandom(taille), os.urandom(taille % 37)
    assert al.gcm_chiffrer(cle, nonce, clair, aad) == AESGCM(cle).encrypt(nonce, clair, aad)


@pytest.mark.parametrize("cle_bits", [512, 1024, 2048])
def test_gcm_cle_longue_authentifie_et_rejette(cle_bits):
    cle, nonce, clair = os.urandom(cle_bits // 8), os.urandom(12), os.urandom(5000)
    c = al.gcm_chiffrer(cle, nonce, clair)
    assert al.gcm_dechiffrer(cle, nonce, c) == (clair, True)
    assert al.gcm_dechiffrer(al.inverser_bit(cle, cle_bits - 1), nonce, c)[1] is False   # un bit de la clé inversé
    altere = bytearray(c); altere[100] ^= 1                                                # 1 bit erroné en ligne
    clair2, ok = al.gcm_dechiffrer(cle, nonce, bytes(altere))
    assert not ok and sum(a != b for a, b in zip(clair2, clair)) == 1
