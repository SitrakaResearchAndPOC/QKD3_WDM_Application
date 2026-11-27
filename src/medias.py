"""Médias transmis : texte, image, audio, vidéo (images + piste audio), tous reproductibles :
  texte  : paragraphe en français (UTF-8) ;
  image  : Allée des Baobabs, Madagascar (donnees_entree/baobabs_morondava.jpg, F. Vassen, CC BY 2.0),
           carré central 256 × 256 × 3 ;
  audio  : phrase musicale synthétique 2 s, 16 kHz, 16 bits (notes avec harmoniques, enveloppe ADSR, souffle) ;
  vidéo  : 30 images 80 × 80 RGB à 12 images/s = 2,5 s (balle qui rebondit, étoile qui tourne, comète, fond à
           vagues) + piste audio 2,5 s à 8 kHz, 16 bits, synchronisée (« boing » à chaque rebond).

Chaque média se sérialise en octets bruts (pixels uint8, échantillons int16 petit-boutiste), seul format chiffré et
transmis ; il se reconstruit à l'identique depuis des octets de même longueur (même déchiffrés avec une mauvaise clé).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

import chemins

TEXTE = (
    "La distribution quantique de clés permet à Alice et Bob de partager une clé secrète dont la sécurité repose "
    "sur les lois de la physique : toute mesure d'Eve perturbe les états quantiques et se trahit par une hausse du "
    "taux d'erreur. La clé finale, obtenue après tamisage, estimation du QBER, réconciliation, vérification et "
    "amplification de confidentialité, chiffre ensuite les messages, les sons, les images et les vidéos envoyés sur "
    "le canal classique, ici une liaison optique cohérente multiplexée en longueur d'onde. "
)


@dataclass
class Media:
    type: str                         # "texte", "image", "audio", "video"
    nom: str
    donnees: dict = field(default_factory=dict)   # texte: str ; image: (H,W[,3]) uint8 ; audio: int16 ; video: images, audio
    fs: int = 0                       # fréquence d'échantillonnage audio (Hz)
    ips: float = 0.0                  # images par seconde (vidéo)

    # ------------------------------------------------------------ sérialisation
    def octets(self) -> bytes:
        d = self.donnees
        if self.type == "texte":            # octets bruts s'ils existent (texte déchiffré : UTF-8 souvent invalide)
            return d["octets"] if "octets" in d else d["texte"].encode("utf-8")
        if self.type == "image":
            return d["image"].astype(np.uint8).tobytes()
        if self.type == "audio":
            return d["audio"].astype("<i2").tobytes()
        return d["images"].astype(np.uint8).tobytes() + d["audio"].astype("<i2").tobytes()

    def depuis_octets(self, b: bytes) -> "Media":
        """Même forme que self, contenu = b (longueur identique)."""
        d = self.donnees
        if self.type == "texte":
            return Media("texte", self.nom, {"texte": b.decode("utf-8", errors="replace"), "octets": b})
        if self.type == "image":
            return Media("image", self.nom, {"image": np.frombuffer(b, np.uint8).reshape(d["image"].shape)})
        if self.type == "audio":
            return Media("audio", self.nom, {"audio": np.frombuffer(b, "<i2").astype(np.int16)}, fs=self.fs)
        n = d["images"].size
        return Media("video", self.nom, {"images": np.frombuffer(b[:n], np.uint8).reshape(d["images"].shape),
                                          "audio": np.frombuffer(b[n:], "<i2").astype(np.int16)},
                     fs=self.fs, ips=self.ips)

    def description(self) -> str:
        d = self.donnees
        if self.type == "texte":
            return f"{len(self.octets())} octets UTF-8"
        if self.type == "image":
            return f"{'×'.join(map(str, d['image'].shape))} pixels uint8"
        if self.type == "audio":
            return f"{len(d['audio']) / self.fs:.2f} s à {self.fs} Hz, 16 bits"
        n, h, w = d["images"].shape[:3]
        return f"{n} images {h}×{w} RGB à {self.ips:g} im/s + audio {len(d['audio']) / self.fs:.2f} s à {self.fs} Hz"


# ------------------------------------------------------------------ médias par défaut
def texte_defaut(repetitions: int = 3) -> Media:
    return Media("texte", "texte", {"texte": TEXTE * repetitions})


# Image de test : Allée des Baobabs, Morondava (Madagascar) — photo Frank Vassen, Wikimedia Commons, CC BY 2.0
# https://commons.wikimedia.org/wiki/File:Allée_des_Baobabs_near_Morondava,_Madagascar.jpg
def image_defaut(taille: int = 256) -> Media:
    """Allée des Baobabs (Madagascar) en couleur : carré central de la photo, ramené à taille × taille × 3."""
    import imageio.v3 as iio
    from skimage import transform
    img = iio.imread(chemins.DONNEES_ENTREE / "baobabs_morondava.jpg")[..., :3]
    h, w = img.shape[:2]
    c = min(h, w)                                             # carré central (la photo fait 1701 × 1276)
    img = img[(h - c) // 2:(h - c) // 2 + c, (w - c) // 2:(w - c) // 2 + c]
    img = transform.resize(img, (taille, taille, 3), anti_aliasing=True, preserve_range=True)
    return Media("image", "baobabs", {"image": np.clip(np.rint(img), 0, 255).astype(np.uint8)})


def _note(f0, t, harmoniques=(1.0, 0.5, 0.3, 0.15)):
    return sum(a * np.sin(2 * np.pi * (k + 1) * f0 * t) for k, a in enumerate(harmoniques))


def _adsr(n, fs, a=0.02, d=0.08, s=0.6, r=0.1):
    env = np.full(n, s)
    na, nd, nr = int(a * fs), int(d * fs), int(r * fs)
    env[:na] = np.linspace(0, 1, na)
    env[na:na + nd] = np.linspace(1, s, nd)
    env[n - nr:] = np.linspace(s, 0, nr)
    return env


def audio_defaut(fs: int = 16000, duree: float = 2.0, graine: int = 0) -> Media:
    rng = np.random.default_rng(graine)
    notes = [261.63, 329.63, 392.00, 523.25, 392.00, 329.63, 293.66, 261.63]   # do mi sol do sol mi ré do
    n_note = int(fs * duree / len(notes))
    t = np.arange(n_note) / fs
    x = np.concatenate([_note(f, t) * _adsr(n_note, fs) for f in notes])
    x = x / np.abs(x).max() * 0.8 + 0.01 * rng.standard_normal(len(x))
    return Media("audio", "melodie", {"audio": np.clip(np.rint(x * 32767), -32768, 32767).astype(np.int16)}, fs=fs)


def _bip(t, t0, duree, f0, f1, amp):
    """Bip glissant de f0 à f1 Hz entre t0 et t0 + duree, enveloppe décroissante."""
    m = (t >= t0) & (t < t0 + duree)
    tau = t[m] - t0
    phase = 2 * np.pi * (f0 * tau + (f1 - f0) * tau ** 2 / (2 * duree))
    out = np.zeros_like(t)
    out[m] = amp * np.sin(phase) * np.exp(-tau / (0.35 * duree))
    return out


def video_defaut(n_images: int = 30, taille: int = 80, ips: float = 12.0, fs: int = 8000) -> Media:
    """Animation courte (2,5 s) : balle qui rebondit (gravité, écrasement au contact), étoile qui tourne et change
    de couleur, comète avec traînée, fond à vagues de couleur, barre de progression ; piste audio synchronisée
    (« boing » à chaque rebond, accord doux, tic à chaque quart de tour de l'étoile)."""
    yy, xx = np.mgrid[0:taille, 0:taille] / (taille - 1)
    images = np.empty((n_images, taille, taille, 3), np.uint8)
    duree = n_images / ips
    periode_rebond = duree / 3                                          # 3 rebonds
    for i in range(n_images):
        t = i / ips
        ph = i / n_images
        # fond : vagues diagonales qui défilent, teinte qui tourne
        onde = 0.5 + 0.5 * np.sin(2 * np.pi * (2.0 * (xx + yy) - 1.5 * ph))
        fond = np.stack([0.15 + 0.35 * onde * (0.5 + 0.5 * np.cos(2 * np.pi * ph)),
                         0.20 + 0.30 * onde * (0.5 + 0.5 * np.sin(2 * np.pi * ph)),
                         0.45 + 0.35 * (1 - onde)], -1)
        # balle : hauteur parabolique (gravité), écrasée au contact du sol
        u = (t % periode_rebond) / periode_rebond                        # 0 -> 1 entre deux rebonds
        h = 4 * u * (1 - u)                                              # 0 au sol, 1 au sommet
        cy = 0.78 - 0.55 * h
        cx = 0.15 + 0.7 * ph
        ecrase = 1 + 0.45 * max(0.0, 1 - h / 0.15)                       # aplatie près du sol
        r = 0.09
        balle = ((xx - cx) / (r * ecrase)) ** 2 + ((yy - cy) / (r / ecrase)) ** 2 < 1
        fond[balle] = (1.0, 0.35, 0.25)
        fond[balle & ((xx - cx + 0.03) ** 2 + (yy - cy + 0.03) ** 2 < 0.0012)] = (1.0, 0.9, 0.85)  # reflet
        # sol
        fond[yy > 0.88] = (0.25, 0.55, 0.25)
        # étoile à 5 branches qui tourne en haut à droite, couleur qui change
        ang = 2 * np.pi * ph
        dx, dy = xx - 0.75, yy - 0.25
        rho, th = np.hypot(dx, dy), np.arctan2(dy, dx)
        etoile = rho < 0.06 + 0.06 * (0.5 + 0.5 * np.cos(5 * (th - ang)))
        fond[etoile] = (0.5 + 0.5 * np.cos(ang), 0.85, 0.5 + 0.5 * np.sin(ang))
        # comète : tête + traînée qui s'estompe
        for k in range(8):
            pk = ph - 0.02 * k
            qx, qy = 0.1 + 0.8 * (pk % 1), 0.12 + 0.05 * np.sin(4 * np.pi * pk)
            m = (xx - qx) ** 2 + (yy - qy) ** 2 < (0.025 - 0.0025 * k) ** 2
            fond[m] = fond[m] * (k / 8) + np.array([1.0, 1.0, 0.75]) * (1 - k / 8)
        # barre de progression
        fond[(yy > 0.95) & (xx < ph + 1 / n_images)] = (0.95, 0.95, 0.95)
        images[i] = np.clip(np.rint(np.clip(fond, 0, 1) * 255), 0, 255)
    # piste audio synchronisée
    t = np.arange(int(fs * duree)) / fs
    son = 0.12 * (np.sin(2 * np.pi * 220 * t) + np.sin(2 * np.pi * 277.2 * t) + np.sin(2 * np.pi * 329.6 * t))
    son *= 0.6 + 0.4 * np.sin(2 * np.pi * t / duree)
    for k in range(1, 4):                                                # « boing » à chaque rebond
        son += _bip(t, k * periode_rebond - 0.02, 0.25, 600, 180, 0.9)
    for k in range(4):                                                   # tic à chaque quart de tour
        son += _bip(t, k * duree / 4, 0.03, 2000, 2000, 0.35)
    audio = np.clip(np.rint(son / np.abs(son).max() * 0.85 * 32767), -32768, 32767).astype(np.int16)
    return Media("video", "animation", {"images": images, "audio": audio}, fs=fs, ips=ips)


def medias_defaut() -> list[Media]:
    return [texte_defaut(), image_defaut(), audio_defaut(), video_defaut()]
