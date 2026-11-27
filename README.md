# Transmission sécurisée de texte, d'audio, d'images et de vidéos sur un canal optique WDM, chiffrés par AES-GCM avec des clés QKD de grande longueur

Code et résultats de l'article *« Secure Transmission of Text, Audio, Images and Video over a WDM Optical Channel
with AES-GCM Encryption Using Extended-Length Quantum Key Distribution BB84 Keys »*.

Chaîne simulée : clés QKD (BB84 à états leurres, analyse de clé finie) de 512, 1024 et 2048 bits → AES-GCM
généralisé aux clés longues → codage LDPC DVB-S2 (4/5) → 11 canaux PDM-16QAM à 32 GBd sur 60 km de fibre (équation
de Manakov, SSFM, EDFA) → réception cohérente et DSP → déchiffrement et vérification de l'étiquette GCM → similarité
avec le média d'origine.

## Organisation

```
pyproject.toml, requirements.txt   installation (paquet qkd_wdm et dépendances)
src/qkd_wdm/                       bibliothèque
  chemins.py                       tous les chemins du projet
  qkd/                             canal_quantique.py (canal de 60 km, QKDY), echange_cles.py (BB84 en clé finie)
  chiffrement/                     aes_long.py (Rijndael à bloc de 128 bits et clé de 128 à 2048 bits, mode GCM)
  optique/                         canal_wdm.py (liaison WDM cohérente, OptiCommPy), fibre.py (SNR : SSFM, modèle GN)
  multimedia/                      medias.py, similarite.py, experiences.py, chaine.py (calcul multimédia complet)
  article/                         figures.py (figures 2 à 15), tableaux.py (tableaux de l'article)
scripts/                           programmes, un par étape (voir ci-dessous)
tests/                             AES et AES-GCM identiques à `cryptography` pour les clés normalisées, médias, critères
donnees/
  entree/                          photo de test : Allée des Baobabs near Morondava, Frank Vassen, Wikimedia Commons, CC BY 2.0
  ldpc_dvbs2/                      matrice de parité LDPC DVB-S2 de taux 4/5
resultats/
  donnees/                         cles, canal_quantique, fibre, multimedia : données de l'article
  figures/                         figures 1 à 15 (la figure 1, schéma bloc, est un dessin)
  tableaux_article.md              tableaux 1 et 2, bilan de la liaison WDM, rejet GCM des clés dont un bit est inversé
```

## Installation

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt      # Linux / macOS : .venv/bin/python
.venv/Scripts/python -m pip install -e .
.venv/Scripts/python -m pytest -q
```

## Programmes

| Programme | Produit | Durée |
|---|---|---|
| `scripts/simuler_canal_quantique.py` | `resultats/donnees/canal_quantique/` (figures 2 et 3) | ≈ 15 min |
| `scripts/simuler_fibre.py` | points SSFM manquants de `resultats/donnees/fibre/` (figure 5) | ≈ 3 min par point |
| `scripts/simuler_multimedia.py` | `resultats/donnees/multimedia/` (figures 6 à 15, tableau 2) | ≈ 35 min |
| `scripts/tracer_figures.py` | `resultats/figures/` (figures 2 à 15) | ≈ 1 min |
| `scripts/ecrire_tableaux.py` | `resultats/tableaux_article.md` | quelques secondes |

Les données de l'article sont fournies : `tracer_figures.py` et `ecrire_tableaux.py` suffisent pour retrouver les
figures et les tableaux. Les trois programmes `simuler_*` refont les calculs et remplacent ces données.

`simuler_multimedia.py` relit les clés de `resultats/donnees/cles/`. Ses options :
- `--nouvelles-cles` : refaire l'échange de clés BB84, qui demande le projet d'analyse de clé finie
  `qkdy_src_skr_version2` (variable d'environnement `QKD_CLE_FINIE_SRC`) ;
- `--fec aucune` : sans codage LDPC. Le décodage LDPC d'OptiCommPy demande environ 7 Go de mémoire libre ; à 32 dB
  de SNR, la liaison ne produit aucune erreur avant décodage, si bien que les médias reçus sont les mêmes.

## Limites

Les clés de plus de 256 bits sortent de la norme AES : il s'agit d'une extension de recherche de Rijndael, sans
analyse de sécurité publiée ; seule la variante à clé de 128, 192 ou 256 bits est validée contre FIPS-197.
