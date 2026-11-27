"""Critères de similarité entre le média réel et un média reçu / déchiffré / chiffré.

Texte  : corrélation de Pearson des octets, des bits (±1) du message entier et des bits du premier bloc de
         256 bits.
Image  : (conventions des articles de chiffrement d'images) MSE sur les niveaux 0–255, PSNR = 10·log10(255²/MSE) (dB), SSIM (Wang et al. 2004 : fenêtre gaussienne
         11 × 11, σ = 1,5, K1 = 0,01, K2 = 0,03), corrélation de Pearson des pixels ; pour juger un chiffré
         (littérature du chiffrement d'images) : NPCR, UACI, entropie de Shannon, corrélation de pixels voisins.
Audio  : SSIM du spectrogramme (« SSIM de l'audio », principe de l'indice NSIM de ViSQOL, Hines et al. 2015),
         corrélation de Pearson, SNR (dB), SNR segmental (trames de 20 ms, borné à [−10, 35] dB), STOI
         (intelligibilité, Taal et al. 2011 ; indicatif hors parole).
Vidéo  : par image, les critères image ; par segment audio de même durée qu'une image, les critères audio.
"""
from __future__ import annotations

import numpy as np

PSNR_MAX = 100.0          # PSNR affiché pour deux images identiques (MSE = 0)


def correlation(a, b) -> float:
    a = np.asarray(a, float).ravel()
    b = np.asarray(b, float).ravel()
    n = min(len(a), len(b))
    a, b = a[:n] - a[:n].mean(), b[:n] - b[:n].mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def _bits(octets: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(bytes(octets), np.uint8)).astype(np.int8)


# ------------------------------------------------------------------ texte et blocs
def texte(reel: bytes, autre: bytes, bloc_bits: int = 256) -> dict:
    br, ba = _bits(reel), _bits(autre)
    n = min(len(br), len(ba))
    return {"corr_octets": correlation(np.frombuffer(reel, np.uint8), np.frombuffer(autre, np.uint8)),
            "corr_bloc_256": correlation(2 * br[:bloc_bits] - 1, 2 * ba[:bloc_bits] - 1),
            "corr_bits": correlation(2 * br[:n] - 1, 2 * ba[:n] - 1)}


# ------------------------------------------------------------------ images
def mse(a, b) -> float:
    """MSE sur les niveaux de gris 0–255 (convention des articles) : mean((a − b)²) ; 0 = identiques."""
    return float(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2))


def psnr(a, b) -> float:
    """PSNR = 10·log10(255²/MSE) (dB) ; images identiques : PSNR_MAX (= ∞)."""
    e = mse(a, b)
    return PSNR_MAX if e == 0 else float(min(PSNR_MAX, 10 * np.log10(255.0 ** 2 / e)))


def ssim(a, b) -> float:
    from skimage.metrics import structural_similarity
    a, b = np.asarray(a), np.asarray(b)
    return float(structural_similarity(a, b, data_range=255, channel_axis=-1 if a.ndim == 3 else None,
                                       gaussian_weights=True, sigma=1.5, use_sample_covariance=False))


def npcr_uaci(a, b) -> tuple[float, float]:
    """NPCR = % de pixels différents ; UACI = intensité moyenne relative des différences (%).
    Valeurs idéales entre une image et un chiffré aléatoire : NPCR ≈ 99,61 %, UACI ≈ 33,46 %."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float((a != b).mean() * 100), float(np.abs(a - b).mean() / 255 * 100)


def entropie(img) -> float:
    """Entropie de Shannon de l'histogramme (bits/pixel ; 8 = idéal pour un chiffré)."""
    h = np.bincount(np.asarray(img, np.uint8).ravel(), minlength=256) / np.asarray(img).size
    h = h[h > 0]
    return float(-(h * np.log2(h)).sum())


def corr_voisins(img, direction: str = "h") -> float:
    """Corrélation entre pixels voisins : h (horizontal), v (vertical), d (diagonal), comme les tableaux des
    articles (≈ 0,9+ pour une image naturelle, ≈ 0 pour un bon chiffré)."""
    x = np.asarray(img, float)
    if x.ndim == 3:
        x = x.mean(-1)
    if direction == "h":
        return correlation(x[:, :-1], x[:, 1:])
    if direction == "v":
        return correlation(x[:-1], x[1:])
    return correlation(x[:-1, :-1], x[1:, 1:])


def image(reel, autre, complet: bool = False) -> dict:
    d = {"MSE": mse(reel, autre), "PSNR": psnr(reel, autre), "SSIM": ssim(reel, autre),
         "corr": correlation(reel, autre)}
    if complet:
        d["NPCR"], d["UACI"] = npcr_uaci(reel, autre)
        d["entropie"] = entropie(autre)
        for direc in ("h", "v", "d"):
            d[f"corr_voisins_{direc}"] = corr_voisins(autre, direc)
    return d


# ------------------------------------------------------------------ audio
def snr(reel, autre) -> float:
    x, y = np.asarray(reel, float), np.asarray(autre, float)
    e = ((x - y) ** 2).sum()
    return PSNR_MAX if e == 0 else float(min(PSNR_MAX, 10 * np.log10((x ** 2).sum() / e)))


def snr_segmental(reel, autre, fs: int, trame_s: float = 0.02) -> float:
    x, y = np.asarray(reel, float), np.asarray(autre, float)
    n = max(1, int(trame_s * fs))
    k = len(x) // n
    xs, es = x[:k * n].reshape(k, n), (x - y)[:k * n].reshape(k, n)
    s = 10 * np.log10(((xs ** 2).sum(1) + 1e-12) / ((es ** 2).sum(1) + 1e-12))
    return float(np.clip(s, -10, 35).mean())


def stoi(reel, autre, fs: int) -> float:
    from pystoi import stoi as _stoi
    try:
        return float(_stoi(np.asarray(reel, float), np.asarray(autre, float), fs, extended=False))
    except Exception:          # signal trop court pour STOI (moins de 30 trames utiles)
        return float("nan")


def spectrogramme_db(x, fs: int, nperseg: int | None = None):
    """(f, t, |STFT|² en dB) ; fenêtre de Hann, recouvrement 3/4 ; fenêtre adaptée aux segments courts."""
    from scipy.signal import stft
    x = np.asarray(x, float)
    nperseg = nperseg or (512 if len(x) >= 8 * 512 else 128)
    f, t, Z = stft(x, fs, nperseg=nperseg, noverlap=3 * nperseg // 4)
    return f, t, 10 * np.log10(np.abs(Z) ** 2 + 1e-10)


def carte_ssim_spectrogramme(reel, autre, fs: int, dynamique_db: float = 80.0, nperseg: int | None = None):
    """(t, carte SSIM locale) entre les deux spectrogrammes (même normalisation que ssim_spectrogramme)."""
    from skimage.metrics import structural_similarity
    _, t, sr = spectrogramme_db(reel, fs, nperseg)
    _, _, sa = spectrogramme_db(autre, fs, nperseg)
    haut = sr.max()
    bas = haut - dynamique_db
    a = (np.clip(sr, bas, haut) - bas) / dynamique_db
    b = (np.clip(sa, bas, haut) - bas) / dynamique_db
    _, carte = structural_similarity(a, b, data_range=1.0, gaussian_weights=True, sigma=1.5,
                                     use_sample_covariance=False, full=True)
    return t, carte


def ssim_spectrogramme(reel, autre, fs: int, dynamique_db: float = 80.0) -> float:
    """« SSIM de l'audio » : SSIM (Wang 2004) entre les spectrogrammes en dB, comme l'indice NSIM de ViSQOL
    (Hines et al., 2015). Les deux spectrogrammes sont ramenés sur la même échelle [0, 1] : dynamique de 80 dB
    sous le maximum du signal réel. 1 = même structure temps-fréquence, ≈ 0 = aucune."""
    from skimage.metrics import structural_similarity
    _, _, sr = spectrogramme_db(reel, fs)
    _, _, sa = spectrogramme_db(autre, fs)
    haut = sr.max()
    bas = haut - dynamique_db
    a = (np.clip(sr, bas, haut) - bas) / dynamique_db
    b = (np.clip(sa, bas, haut) - bas) / dynamique_db
    if min(a.shape) >= 11:
        return float(structural_similarity(a, b, data_range=1.0, gaussian_weights=True, sigma=1.5,
                                           use_sample_covariance=False))
    w = min(a.shape) - (1 - min(a.shape) % 2)                 # segment très court : fenêtre impaire ≤ taille
    return float(structural_similarity(a, b, data_range=1.0, win_size=max(3, w)))


def audio(reel, autre, fs: int, avec_stoi: bool = True) -> dict:
    d = {"corr": correlation(reel, autre), "SNR": snr(reel, autre), "SSIM_spectro": ssim_spectrogramme(reel, autre, fs),
         "SNR_seg": snr_segmental(reel, autre, fs)}
    if avec_stoi:
        d["STOI"] = stoi(reel, autre, fs)
    return d


# ------------------------------------------------------------------ vidéo
def video_par_image(reel, autre) -> dict:
    """Critères image pour chaque image : {'SSIM': [..], 'PSNR': [..], 'MSE': [..], 'corr': [..]}."""
    lignes = [image(a, b) for a, b in zip(reel.donnees["images"], autre.donnees["images"])]
    return {k: np.array([ligne[k] for ligne in lignes]) for k in lignes[0]}


def video_audio_par_image(reel, autre) -> dict:
    """Critères audio sur chaque segment de piste audio de durée 1/ips (aligné sur les images)."""
    n = len(reel.donnees["images"])
    xa, ya = reel.donnees["audio"], autre.donnees["audio"]
    seg = len(xa) // n
    lignes = [audio(xa[i * seg:(i + 1) * seg], ya[i * seg:(i + 1) * seg], reel.fs, avec_stoi=False)
              for i in range(n)]
    d = {k: np.array([ligne[k] for ligne in lignes]) for k in lignes[0]}
    # SSIM du spectrogramme : carte calculée sur TOUTE la piste (stable), moyennée sur la durée de chaque image
    t, carte = carte_ssim_spectrogramme(xa, ya, reel.fs, nperseg=256)
    duree = seg / reel.fs
    d["SSIM_spectro"] = np.array([carte[:, (t >= i * duree) & (t < (i + 1) * duree)].mean() for i in range(n)])
    return d


def mesurer(reel, autre, complet: bool = False, avec_stoi: bool = True) -> dict:
    """Critères globaux selon le type du média (Media de medias.py)."""
    if reel.type == "texte":
        return texte(reel.octets(), autre.octets())
    if reel.type == "image":
        return image(reel.donnees["image"], autre.donnees["image"], complet)
    if reel.type == "audio":
        return audio(reel.donnees["audio"], autre.donnees["audio"], reel.fs, avec_stoi)
    d = {f"image_{k}": float(np.mean(v)) for k, v in video_par_image(reel, autre).items()}
    d.update({f"audio_{k}": v for k, v in audio(reel.donnees["audio"], autre.donnees["audio"], reel.fs,
                                                   avec_stoi).items()})
    return d
