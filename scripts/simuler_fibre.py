"""Figure 5 : points SSFM de la liaison WDM (seuls les points absents de resultats/donnees/fibre/ sont calculés)."""
from qkd_wdm.optique import fibre

if __name__ == "__main__":
    for r in fibre.points_puissance() + fibre.points_distance():
        print(f"P = {r['P']:+.1f} dBm, L = {r['L']:g} km : SNR {r['snr_db']:.2f} dB")
