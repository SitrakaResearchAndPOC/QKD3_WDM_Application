"""Figures 2 à 15 de l'article (en anglais), dessinées à la taille d'impression (16 cm de large, texte de 7 à 8,5 pt),
à partir des données de resultats/donnees/. La figure 1 (schéma bloc) est un dessin :
resultats/figures/figure_01_block_diagram.png.

Programme : scripts/tracer_figures.py
"""
from __future__ import annotations

import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from qkd_wdm import chemins  # noqa: E402
from qkd_wdm.multimedia.experiences import CAS, lire_similarites  # noqa: E402

COULEURS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
ENCRE, ENCRE2, GRILLE = "#0b0b0b", "#52514e", "#e4e3df"
COULEUR_BIT = {1: COULEURS[0], 256: COULEURS[1], 512: COULEURS[2], 1024: COULEURS[4], 2048: COULEURS[6]}
W = 6.3                                             # pouces : largeur d'impression (16 cm)
DPI = 200
plt.rcParams.update({"figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "axes.edgecolor": ENCRE2,
                     "axes.labelcolor": ENCRE, "xtick.color": ENCRE2, "ytick.color": ENCRE2, "axes.grid": True,
                     "grid.color": GRILLE, "grid.linewidth": 0.6, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "font.size": 8, "axes.titlesize": 8.5,
                     "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
                     "axes.titlepad": 3.5, "lines.linewidth": 1.2, "figure.constrained_layout.use": True})
MM = chemins.MULTIMEDIA
TAILLES_CLE = (512, 1024, 2048)


# ------------------------------------------------------------------ outils
def sauver(fig, nom: str) -> None:
    """Enregistre la figure dans resultats/figures/ et la ferme."""
    chemins.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(chemins.FIGURES / nom, dpi=DPI)
    plt.close(fig)
    print(nom)


def legende_bas(fig, axes_ou_handles, ncol=None) -> None:
    """Une seule légende, sous les panneaux (sans doublons)."""
    if isinstance(axes_ou_handles, tuple):
        h, etiquettes = axes_ou_handles
    else:
        h, etiquettes = [], []
        for ax in np.atleast_1d(axes_ou_handles).flat:
            for hh, ll in zip(*ax.get_legend_handles_labels()):
                if ll not in etiquettes:
                    h.append(hh), etiquettes.append(ll)
    fig.legend(h, etiquettes, loc="outside lower center", ncol=ncol or len(etiquettes), frameon=False)


def echelle(ax, valeurs, marge: float = 0.1) -> None:
    """Axe y de (min − marge) à (max + marge), marge = 10 % de l'étendue des valeurs finies."""
    v = np.asarray([x for x in np.ravel(valeurs) if np.isfinite(x)], float)
    if v.size == 0:
        return
    lo, hi = float(v.min()), float(v.max())
    m = marge * (hi - lo) if hi > lo else max(marge * abs(hi), 0.01)
    ax.set_ylim(lo - m, hi + m)


def moyenne_glissante(y, fenetre: int) -> np.ndarray:
    """Moyenne glissante centrée (bords : fenêtre tronquée)."""
    y = np.asarray(y, float)
    noyau = np.ones(fenetre)
    return np.convolve(y, noyau, "same") / np.convolve(np.ones_like(y), noyau, "same")


# ------------------------------------------------------------------ 2-4 : canal quantique
def f02_canal_quantique():
    """Figure 2 : atténuation, perte et QBER du canal quantique en fonction du temps."""
    from qkd_wdm.qkd import canal_quantique
    z, s = np.load(chemins.CANAL_QUANTIQUE / "canal_quantique_qkdpy.npz"), canal_quantique.simuler()
    fig, ax = plt.subplots(3, 1, figsize=(W, 4.6), sharex=True)
    ax[0].plot(s["t"][::10], s["alpha"][::10], lw=0.5, alpha=0.5, color=COULEURS[0], label="α(t), 10 ms step")
    ax[0].plot(z["t"], z["alpha"], "o-", ms=2, lw=0.8, color=COULEURS[0], label="QKDY channel, 2 s window")
    ax[0].set_ylabel("α (dB/km)")
    ax[1].plot(z["t"], z["perte_dB"], "o-", ms=2, lw=0.8, color=COULEURS[1])
    ax[1].set_ylabel("loss (dB)")
    ax[2].plot(z["t"], 100 * z["E_mu"], ".", ms=3, color=COULEURS[2], label="QBER measured with QKDY")
    ax[2].plot(z["t"], 100 * z["E_mu_analytique"], "-", lw=1, color=ENCRE, label="analytical model")
    ax[2].set_ylabel("QBER (%)")
    ax[2].set_xlabel("time (s)")
    legende_bas(fig, ax, ncol=2)
    sauver(fig, "figure_02_quantum_channel_qkdy.png")


def f03_taux_cle():
    """Figure 3 : taux de clé sécurisée en fonction du temps."""
    z = np.load(chemins.CANAL_QUANTIQUE / "canal_quantique_qkdpy.npz")
    fig, ax = plt.subplots(figsize=(W, 3.0))
    ax.plot(z["t"], 1e3 * z["R"], ".", ms=3, color=COULEURS[0], label="measured with QKDY")
    ax.plot(z["t"], 1e3 * moyenne_glissante(z["R"], 10), "-", lw=1.5, color=COULEURS[0], label="moving average (20 s)")
    ax.plot(z["t"], 1e3 * z["R_analytique"], "-", lw=0.9, color=ENCRE, label="analytical model")
    ax.plot(z["t"], 1e3 * z["R_qkdpy_formule"], "--", lw=1.1, color=COULEURS[1], label="simplified QKDY formula")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("secure key rate\n(10⁻³ bit per pulse)")
    legende_bas(fig, ax, ncol=2)
    sauver(fig, "figure_03_secure_key_rate_vs_time.png")


def f04_qber_distance():
    """Figure 4 : QBER nominal et QBER des impulsions à un photon en fonction de la distance."""
    from qkd_wdm.qkd import canal_quantique
    d = canal_quantique.qber_distance(canal_quantique.simuler()["ed_moyen"])
    L = d["L_km"]
    fig, ax = plt.subplots(figsize=(W, 2.8))
    ax.plot(L, 100 * d["E_mu"], color=COULEURS[2], lw=1.8, label="nominal QBER")
    ax.plot(L, 100 * d["e1"], color=COULEURS[4], lw=1.4, ls="--", label="single-photon QBER")
    ax.axhline(11, color=COULEURS[7], ls=":", lw=1.1, label="BB84 limit (11 %)")
    i = int(np.argmin(np.abs(L - 60)))
    ax.plot([60], [100 * d["E_mu"][i]], "o", ms=5, color=COULEURS[1], label=f"60 km: {100 * d['E_mu'][i]:.2f} %")
    ax.set_ylim(0, 25)
    ax.set_xlabel("distance (km)")
    ax.set_ylabel("QBER (%)")
    ax.legend(loc="upper left")
    sauver(fig, "figure_04_qber_vs_distance.png")


# ------------------------------------------------------------------ 5 : canal classique
def f05_snr():
    """Figure 5 : SNR de la liaison WDM en fonction de la puissance (a) et de la distance (b)."""
    from qkd_wdm.optique import fibre
    pts_P, pts_L = fibre.points_puissance(), fibre.points_distance()
    P = np.array([float(r["P"]) for r in pts_P]); snr = np.array([float(r["snr_db"]) for r in pts_P])
    L = np.array([float(r["L"]) for r in pts_L]); snr_L = np.array([float(r["snr_db"]) for r in pts_L])
    Pg = np.linspace(P.min(), P.max(), 100)
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.6))
    a.plot(P, snr, "o-", ms=3.5, color=COULEURS[0], label="SSFM simulation")
    a.plot(Pg, fibre.snr_modele_gn(Pg), "-", lw=1.3, color=COULEURS[1], label="GN model")
    i = int(np.argmax(snr))
    a.annotate(f"optimum: {abs(P[i]):.0f} dBm, {snr[i]:.1f} dB", (P[i], snr[i]), xytext=(0, 8),
               textcoords="offset points", ha="center", fontsize=7, bbox=dict(fc="white", ec="none", pad=0.4))
    a.set_xlabel("power per channel (dBm)"); a.set_ylabel("SNR (dB)")
    a.set_title("(a) 60 km"); a.legend(loc="lower center")
    b.plot(L, snr_L, "o-", ms=3.5, color=COULEURS[0])
    b.set_xlabel("distance (km)"); b.set_ylabel("SNR (dB)")
    b.set_title("(b) −18 dBm per channel")
    sauver(fig, "figure_05_snr_vs_power_and_distance.png")


# ------------------------------------------------------------------ 6-8 : clé dont un bit est inversé
LIBELLES = {"corr_bloc_256": "correlation\n(256-bit block)", "corr_octets": "byte\ncorrelation",
            "corr_bits": "bit correlation\n(whole message)", "MSE": "MSE", "PSNR": "PSNR (dB)", "SSIM": "SSIM",
            "corr": "correlation", "SSIM_spectro": "spectrogram\nSSIM", "SNR": "SNR (dB)"}


def f06_08_bit_inverse():
    """Figures 6 à 8 : similarité avec le texte, l'image et l'audio pour chaque bit inversé."""
    for media, criteres, nom in (("texte", ("corr_bits", "corr_octets", "corr_bloc_256"), "figure_06_flipped_key_bit_text.png"),
                                 ("image", ("MSE", "PSNR", "SSIM", "corr"), "figure_07_flipped_key_bit_image.png"),
                                 ("audio", ("SSIM_spectro", "corr", "SNR"), "figure_08_flipped_key_bit_audio.png")):
        z = np.load(MM / f"balayage_{media}.npz")
        fig, axes = plt.subplots(3, len(criteres), figsize=(W, 4.7), squeeze=False)
        for i, n in enumerate(TAILLES_CLE):
            bit = z[f"{n}_GCM_bit"]
            for j, k in enumerate(criteres):
                ax, y = axes[i, j], z[f"{n}_GCM_{k}"]
                ax.plot(bit, y, "-", lw=0.5, alpha=0.6, color=COULEURS[0], label="value for each flipped bit")
                ax.plot(bit, moyenne_glissante(y, max(8, n // 32)), "-", lw=1.5, color=COULEURS[3],
                        label="moving average (1/32 of the key)")
                echelle(ax, y)
                ax.set_xlim(0, n + 1)
                if i == 0:
                    ax.set_title(LIBELLES[k])
                if j == 0:
                    ax.set_ylabel(f"{n}-bit key")
                if i == 2:
                    ax.set_xlabel("index of the flipped bit")
        legende_bas(fig, axes[0, 0].get_legend_handles_labels())
        sauver(fig, nom)


# ------------------------------------------------------------------ 9 : similarité, tous médias
# (libellé, type de média, marqueur) ; couleur = rang dans la liste
SERIES = (("text", "texte", "o"), ("image", "image", "s"), ("audio", "audio", "^"),
          ("video (frames)", "video", "D"), ("video (sound)", "video", "v"))
PANNEAUX = (("(a) correlation", {"text": "corr_octets", "image": "corr", "audio": "corr",
                                 "video (frames)": "image_corr", "video (sound)": "audio_corr"}),
            ("(b) SSIM or\nspectrogram SSIM", {"image": "SSIM", "audio": "SSIM_spectro",
                                              "video (frames)": "image_SSIM", "video (sound)": "audio_SSIM_spectro"}),
            ("(c) PSNR or SNR (dB)", {"image": "PSNR", "audio": "SNR", "video (frames)": "image_PSNR",
                                      "video (sound)": "audio_SNR"}))


def f09_similarite():
    """Figure 9 : chiffré, bonne clé et bit 1 inversé, pour tous les médias (clé de 2048 bits)."""
    comp = lire_similarites()
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.7))
    for ax, (titre, criteres) in zip(axes.flat, PANNEAUX):
        for c, (nom, k) in enumerate(criteres.items()):
            rang, (_, t, marque) = next((r, s) for r, s in enumerate(SERIES) if s[0] == nom)
            y = np.array([comp.get((t, cas, 2048), {}).get(k, np.nan) for cas in CAS], float)
            if titre.startswith("(c)"):
                y = np.where(y >= 100, 30.0, y)           # PSNR/SNR infinis (médias identiques) placés à « ∞ »
            x = np.arange(3) + (c - (len(criteres) - 1) / 2) * 0.15
            ax.plot(x, y, marque, ms=5.5, color=COULEURS[rang], mec="white", mew=0.8, label=nom)
        ax.set_xticks(range(3), ["ciphertext", "correct\nkey", "bit 1\nflipped"])
        ax.set_xlim(-0.55, 2.55)
        ax.set_title(titre)
        if titre.startswith("(c)"):
            ax.set_ylim(-20, 34)
            ax.set_yticks([-20, -10, 0, 10, 20, 30], ["−20", "−10", "0", "10", "20", "∞"])
            ax.axhline(25, color=GRILLE, lw=0.8, ls="--")
        else:
            echelle(ax, np.concatenate([ligne.get_ydata() for ligne in ax.get_lines()]), marge=0.12)
    legende_bas(fig, axes)
    sauver(fig, "figure_09_similarity_all_media.png")


# ------------------------------------------------------------------ 10-13 : audio et image transmis (clé de 2048 bits)
NOMS4 = ("(a) original", "(b) AES-GCM ciphertext", "(c) decrypted, bit 1 flipped", "(d) received after the fiber")


def f10_11_audio(m):
    """Figures 10 et 11 : spectrogrammes et formes d'onde de l'audio."""
    from qkd_wdm.multimedia.similarite import spectrogramme_db, ssim_spectrogramme
    fs = int(m["fs"])
    sig = [m["audio_reel"], m["audio_chiffre"], m["audio_faux"], m["audio_recu"]]
    _, _, ref = spectrogramme_db(sig[0], fs)
    fig, axes = plt.subplots(2, 2, figsize=(W, 4.0), sharex=True, sharey=True)
    for ax, nom, x in zip(axes.flat, NOMS4, sig):
        f, t, s = spectrogramme_db(x, fs)
        im = ax.pcolormesh(t, f / 1000, s, vmin=ref.max() - 80, vmax=ref.max(), cmap="magma", shading="auto")
        ax.set_title(f"{nom} — SSIM {ssim_spectrogramme(sig[0], x, fs):.3f}")
        ax.grid(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("frequency (kHz)")
    for ax in axes[1]:
        ax.set_xlabel("time (s)")
    fig.colorbar(im, ax=axes, label="dB", shrink=0.9)
    sauver(fig, "figure_10_audio_spectrograms.png")
    fig, axes = plt.subplots(4, 1, figsize=(W, 3.8), sharex=True)
    for j, (ax, nom, x) in enumerate(zip(axes, NOMS4, sig)):
        ax.plot(np.arange(len(x)) / fs, x / 32768, lw=0.35, color=COULEURS[j])
        ax.set_title(nom, loc="left")
        ax.set_ylim(-1.05, 1.05)
        ax.set_yticks([-1, 0, 1])
    axes[-1].set_xlabel("time (s)")
    fig.supylabel("normalized amplitude", fontsize=8)
    sauver(fig, "figure_11_audio_waveforms.png")


def f12_galerie(m):
    """Figure 12 : image d'origine, chiffrée, déchiffrée avec le bit 1 inversé, reçue."""
    from qkd_wdm.multimedia import similarite
    imgs = [m["image_reel"], m["image_chiffre"], m["image_faux"], m["image_recu"]]
    titres = ("(a) original image", "(b) AES-GCM encrypted", "(c) decrypted,\nbit 1 flipped",
              "(d) received after\nthe fiber")
    fig, axes = plt.subplots(1, 4, figsize=(W, 2.15))
    for k, (ax, t, im) in enumerate(zip(axes, titres, imgs)):
        ax.imshow(im.astype(np.uint8))
        ax.set_title(t)
        if k:
            d = similarite.image(imgs[0], im)
            ps = "∞" if d["PSNR"] >= 100 else f"{d['PSNR']:.1f}"
            ax.set_xlabel(f"SSIM {d['SSIM']:.3f}\nPSNR {ps} dB", fontsize=7)
        else:
            ax.set_xlabel("photo F. Vassen,\nCC BY 2.0", fontsize=7)
        ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
    sauver(fig, "figure_12_image_gallery.png")


def f13_histogrammes(m):
    """Figure 13 : histogrammes et nuages de pixels voisins (H, V, D) par canal de couleur."""
    from qkd_wdm.multimedia.similarite import corr_voisins
    canaux = (("red", "#e34948"), ("green", "#008300"), ("blue", "#2a78d6"))
    decalages = (("H", "horizontal", 0, 1), ("V", "vertical", 1, 0), ("D", "diagonal", 1, 1))
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(6, 4, figsize=(W, 8.4))
    for b, (nom, im) in enumerate((("original", m["image_reel"]), ("encrypted", m["image_chiffre"]))):
        im = np.asarray(im, float)
        for c, (canal, couleur) in enumerate(canaux):
            x, ligne = im[..., c], 3 * b + c
            ax = axes[ligne, 0]
            ax.hist(x.ravel(), bins=128, range=(0, 255), color=couleur)
            ax.set_title(f"{nom}, {canal} channel")
            ax.set_ylabel("pixels")
            for k, (court, direction, dy, dx) in enumerate(decalages, start=1):
                i = rng.integers(0, x.shape[0] - dy, 2500); j = rng.integers(0, x.shape[1] - dx, 2500)
                ax = axes[ligne, k]
                ax.plot(x[i, j], x[i + dy, j + dx], ".", ms=1.3, color=couleur)
                ax.set_xlim(0, 255), ax.set_ylim(0, 255)
                ax.set_xticks([0, 128, 255]), ax.set_yticks([0, 128, 255])
                ax.set_title(f"{court}: r = {corr_voisins(x, direction[0]):.4f}")
    for ax in axes[-1, 1:]:
        ax.set_xlabel("pixel")
    axes[-1, 0].set_xlabel("level")
    sauver(fig, "figure_13_histograms_HVD.png")


# ------------------------------------------------------------------ 14-15 : séquences de la vidéo
def _bit_inverse(nom: str) -> int:
    """« bit 256 inversé » -> 256."""
    return int(re.search(r"bit (\d+)", nom).group(1))


SEQUENCES = ((("image_SSIM", "image_PSNR", "image_MSE", "image_corr"), ("SSIM", "PSNR (dB)", "MSE", "correlation"),
              "figure_14_video_image_sequence.png"),
             (("audio_SSIM_spectro", "audio_corr", "audio_SNR", "audio_SNR_seg"),
              ("spectrogram\nSSIM", "correlation", "SNR (dB)", "segmental SNR\n(dB)"),
              "figure_15_video_audio_sequence.png"))


def _sequences_bits_inverses() -> dict:
    """{taille de clé: {« bit b inversé »: {critère: valeurs par image}}}."""
    par_cle = {}
    for n in TAILLES_CLE:
        z = np.load(MM / f"video_par_image_{n}.npz")
        courbes = {}
        for cle in z.files:
            nom, k = cle.split("|")
            courbes.setdefault(nom, {})[k] = z[cle]
        par_cle[n] = {nom: d for nom, d in courbes.items() if nom.endswith("inversé")}
    return par_cle


def _tracer_sequence(ax, courbes: dict, critere: str) -> None:
    """Une courbe par bit inversé, même couleur pour une même position quelle que soit la taille de la clé."""
    valeurs = []
    for nom, d in sorted(courbes.items(), key=lambda x: _bit_inverse(x[0])):
        b, y = _bit_inverse(nom), np.asarray(d[critere], float)
        ax.plot(np.arange(1, len(y) + 1), y, "-o", ms=2, lw=0.9, color=COULEUR_BIT[b], label=f"bit no. {b}")
        valeurs.append(y)
    echelle(ax, np.concatenate(valeurs))


def _legende_par_bit(fig, axes) -> None:
    """Légende commune, triée par numéro de bit."""
    h, etiquettes = [], []
    for ax in axes.flat:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in etiquettes:
                h.append(hh), etiquettes.append(ll)
    ordre = np.argsort([int(x.split()[2]) for x in etiquettes])
    legende_bas(fig, ([h[o] for o in ordre], [etiquettes[o] for o in ordre]))


def f14_15_sequences():
    """Figures 14 et 15 : critères image par image et audio de la vidéo, bits inversés 1, N/2, N."""
    par_cle = _sequences_bits_inverses()
    for criteres, libelles, nom_fig in SEQUENCES:
        fig, axes = plt.subplots(4, 3, figsize=(W, 6.4), sharex=True)
        for jc, n in enumerate(TAILLES_CLE):
            for i, k in enumerate(criteres):
                _tracer_sequence(axes[i, jc], par_cle[n], k)
            axes[0, jc].set_title(f"{n}-bit key")
            axes[-1, jc].set_xlabel("frame index")
        for i, libelle in enumerate(libelles):
            axes[i, 0].set_ylabel(libelle)
        _legende_par_bit(fig, axes)
        sauver(fig, nom_fig)


def tracer_tout():
    """Figures 2 à 15."""
    f02_canal_quantique(); f03_taux_cle(); f04_qber_distance(); f05_snr(); f06_08_bit_inverse(); f09_similarite()
    m = dict(np.load(MM / "medias_transmis.npz"))
    f10_11_audio(m); f12_galerie(m); f13_histogrammes(m)
    f14_15_sequences()
