# Tables of the article

## Table 1. Production of the shared keys by finite-key BB84 (12 dB, irregular LDPC code)

| Target key (bits) | Sifted key (bits) | Sacrificed fraction | Estimated QBER | Reconciliation leakage (bits) | Secure length ℓ (bits) | Identical keys |
|---|---|---|---|---|---|---|
| 512 | 8,625 | 0.33 | 3.44 % | 1,391 | 831 | yes |
| 1024 | 11,301 | 0.35 | 2.35 % | 1,990 | 1,379 | yes |
| 2048 | 16,430 | 0.25 | 2.87 % | 2,933 | 2,878 | yes |

## Table 2. Similarity with the original medium (2048-bit key)

| Medium and criterion | AES-GCM ciphertext | Decrypted, correct key | Decrypted, key with bit 1 flipped |
|---|---|---|---|
| Text: byte correlation | 0.0161 | 1 | 0.0181 |
| Text: bit correlation | -0.0076 | 1 | 0.0009 |
| Image: MSE | 9,811.8 | 0 | 9,840.2 |
| Image: PSNR (dB) | 8.21 | ∞ | 8.20 |
| Image: SSIM | 0.0086 | 1 | 0.0094 |
| Image: NPCR (%) | 99.58 | 0 | 99.59 |
| Image: UACI (%) | 31.77 | 0 | 31.78 |
| Audio: spectrogram SSIM | 0.0609 | 1 | 0.0579 |
| Audio: correlation | 0.0030 | 1 | -0.0026 |
| Audio: SNR (dB) | -7.37 | ∞ | -7.41 |
| Audio: segmental SNR (dB) | -7.67 | 35 | -7.70 |
| Video: frame SSIM | 0.0087 | 1 | 0.0091 |
| Video: NPCR (%) | 99.61 | 0 | 99.62 |

## Transmission of the 12 ciphertexts over the 60 km WDM link

SNR 31.99 dB, BER before LDPC 0.00e+00, after LDPC 0.00e+00, uncorrected LDPC codewords: 0.

| Medium | Key (bits) | Erroneous ciphertext bits | GCM tag |
|---|---|---|---|
| text | 512 | 0 | valid |
| image | 512 | 0 | valid |
| audio | 512 | 0 | valid |
| video | 512 | 0 | valid |
| text | 1024 | 0 | valid |
| image | 1024 | 0 | valid |
| audio | 1024 | 0 | valid |
| video | 1024 | 0 | valid |
| text | 2048 | 0 | valid |
| image | 2048 | 0 | valid |
| audio | 2048 | 0 | valid |
| video | 2048 | 0 | valid |

## Keys with one flipped bit: GCM tag check

| Medium | Key (bits) | Keys tested | Rejected by GCM |
|---|---|---|---|
| text | 512 | 512 | 100.00 % |
| text | 1024 | 1024 | 100.00 % |
| text | 2048 | 2048 | 100.00 % |
| image | 512 | 512 | 100.00 % |
| image | 1024 | 1024 | 100.00 % |
| image | 2048 | 2048 | 100.00 % |
| audio | 512 | 512 | 100.00 % |
| audio | 1024 | 1024 | 100.00 % |
| audio | 2048 | 2048 | 100.00 % |
