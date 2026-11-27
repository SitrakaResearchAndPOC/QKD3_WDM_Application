# Transmission sécurisée de texte, d'audio, d'images et de vidéos sur un canal optique WDM, chiffrés par AES-GCM avec des clés QKD de grande longueur

Code et résultats de l'article *« Secure Transmission of Text, Audio, Images and Video over a WDM Optical Channel
with AES-GCM Encryption Using Extended-Length Quantum Key Distribution BB84 Keys »*.

Chaîne simulée : clés QKD (BB84 à états leurres, analyse de clé finie) de 512, 1024 et 2048 bits → AES-GCM
généralisé aux clés longues → codage LDPC DVB-S2 (4/5) → 11 canaux PDM-16QAM à 32 GBd sur 60 km de fibre (équation
de Manakov, SSFM, EDFA) → réception cohérente et DSP → déchiffrement et vérification de l'étiquette GCM → similarité
avec le média d'origine.

## Organisation

| Dossier / fichier | Contenu |
|---|---|
| `src/aes_long.py` | AES (Rijndael) généralisé aux clés de 512 à 2048 bits, Nr = max(Nb, Nk) + 6 tours ; mode GCM (NIST SP 800-38D) |
| `src/cles_qkd.py` | Échange des clés partagées (BB84 en clé finie, Tomamichel et al. 2012) |
| `src/canal_quantique.py` | Canal quantique variable de 60 km : modèle analytique et simulation avec QKDY (`qkdpy.QuantumChannel`) |
| `src/canal_wdm.py` | Liaison WDM cohérente (OptiCommPy) : émetteur, SSFM, récepteur et DSP, LDPC DVB-S2 |
| `src/fibre.py` | SNR de la liaison en fonction de la puissance et de la distance (SSFM) et modèle GN |
| `src/medias.py`, `src/similarite.py`, `src/experiences.py` | Médias de test, critères de similarité, chiffrement et clé dont un bit est inversé |
| `src/multimedia.py` | Calcul complet de la partie multimédia |
| `src/figures_article.py`, `src/tableaux_article.py` | Figures 2 à 15 et tableaux 1 et 2 de l'article |
| `tests/` | Tests (AES et AES-GCM identiques à `cryptography` pour les clés normalisées, médias, critères) |
| `donnees_entree/` | Photo de test : *Allée des Baobabs near Morondava, Madagascar*, Frank Vassen, Wikimedia Commons, CC BY 2.0 |
| `ldpc_alist/` | Matrices de parité LDPC DVB-S2 |
| `resultats/` | Données de l'article, figures (`figures/`) et tableaux (`tableaux_article.md`) |

La figure 1 (schéma bloc) est un dessin : `resultats/figures/figure_01_block_diagram.png`.

## Installation

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt      # Linux / macOS : .venv/bin/python
.venv/Scripts/python -m pytest -q
```

## Reproduire les résultats

```bash
.venv/Scripts/python src/figures_article.py     # figures 2 à 15, à partir des données de resultats/ (1 min)
.venv/Scripts/python src/tableaux_article.py    # tableaux 1 et 2
```

Pour refaire les calculs eux-mêmes (les données de `resultats/` sont alors remplacées) :

```bash
.venv/Scripts/python src/canal_quantique.py     # figures 2 et 3 : 500 fenêtres × 10⁶ impulsions
.venv/Scripts/python src/fibre.py               # figure 5 : points SSFM manquants (≈ 3 min par point)
.venv/Scripts/python src/multimedia.py          # figures 6 à 15 et tableau 2 (≈ 35 min)
```

`multimedia.py` relit les clés de `resultats/cles/`. Pour échanger de nouvelles clés (`--nouvelles-cles`), le
projet d'analyse de clé finie `qkdy_src_skr_version2` est nécessaire (variable d'environnement `QKD_CLE_FINIE_SRC`).
Le décodage LDPC d'OptiCommPy demande environ 7 Go de mémoire libre ; à 32 dB de SNR, la liaison ne produit aucune
erreur avant décodage, si bien que `--fec aucune` donne les mêmes médias reçus.

## Limites

Les clés de plus de 256 bits sortent de la norme AES : il s'agit d'une extension de recherche de Rijndael, sans
analyse de sécurité publiée ; seule la variante à clé de 128, 192 ou 256 bits est validée contre FIPS-197.
