"""Médias : sérialisation sans perte ; déchiffrement avec la bonne clé = identité ; critères de similarité."""
import os

import numpy as np
import pytest

from qkd_wdm.chiffrement import aes_long as al
from qkd_wdm.multimedia import experiences
from qkd_wdm.multimedia import medias
from qkd_wdm.multimedia import similarite


@pytest.mark.parametrize("media", medias.medias_defaut(), ids=lambda m: m.type)
def test_bonne_cle_rend_le_media(media):
    cle = os.urandom(256)
    rendu, ok = experiences.dechiffrer_verifier(media, cle, experiences.chiffrer_media(media, cle))
    assert ok and rendu.octets() == media.octets()


def test_bit_inverse_rejete_par_gcm():
    m, cle = medias.texte_defaut(), os.urandom(64)
    _, ok = experiences.dechiffrer_verifier(m, al.inverser_bit(cle, 0), experiences.chiffrer_media(m, cle))
    assert not ok


def test_texte_dechiffre_garde_ses_octets():
    m = medias.texte_defaut()
    b = os.urandom(len(m.octets()))
    assert m.depuis_octets(b).octets() == b          # même UTF-8 invalide


def test_criteres_image():
    img = medias.image_defaut().donnees["image"]
    assert similarite.ssim(img, img) == pytest.approx(1.0)
    assert similarite.psnr(img, img) == similarite.PSNR_MAX
    bruit = np.random.default_rng(0).integers(0, 256, img.shape, dtype=np.uint8)
    npcr, uaci = similarite.npcr_uaci(img, bruit)
    assert npcr > 99 and 25 < uaci < 45


def test_correlation_bits_aleatoires():
    rng = np.random.default_rng(1)
    a, b = rng.integers(0, 2, 10**5), rng.integers(0, 2, 10**5)
    assert abs(similarite.correlation(a, b)) < 0.02
