# Roadmap

Focused next steps for moving `quantum-polygraph-poc` beyond first-order synthetic bitstreams:

1. **NIST SP 800-90C `RBG3` continuous health-monitoring profile**
   - *Why it matters now*: NIST published SP 800-90C as a final standard in September 2025, specifying `RBG3` full-entropy constructions that draw continuously from an SP 800-90B entropy source; bounding detection delay before degraded raw bits reach downstream consumers directly supports `RBG3`-style fail-stop design.
   - *Source*: https://csrc.nist.gov/pubs/sp/800/90/c/final

2. **BSI AIS 20 / AIS 31 v3.0 (`PTG.2_2024` / `PTG.3_2024`) stochastic-model online checks**
   - *Why it matters now*: BSI's Mathematical/Technical Reference v3.0 (September 2024) and transition policy (April 2025) harmonize German Common Criteria physical RNG evaluation with SP 800-90B while requiring online tests matched to an explicit physical noise model rather than generic black-box suites.
   - *Source*: https://www.bsi.bund.de/EN/Themen/Unternehmen-und-Organisationen/Informationen-und-Empfehlungen/Kryptografie/Zufallszahlengenerator/zufallszahlengenerator.html

3. **Live USB-UART raw ADC capture adapter for EntropyLoop**
   - *Why it matters now*: Quantum Village's open-source phase-diffusion QRNG *EntropyLoop* (released April 2026) samples 12-bit laser-interference pulses on an RP2040 before SHA-512 hashing on Core 1; adding an optional `pyserial` reader for raw pre-hash ADC bitplanes lets `StreamingAuditor` monitor real optical phase-diffusion hardware in real time.
   - *Source*: https://github.com/QuantumVillage/EntropyLoop

4. **Higher-order context-tree and SP 800-90B §6.3 predictor e-detectors**
   - *Why it matters now*: Lag-1 Markov transitions miss lag-$k$ ($k > 1$) correlations from laser pulse-repetition aliasing or ring-buffer coupling; turning SP 800-90B §6.3 predictors (Lag, MultiMMC, LZ78Y) into sequential betting martingales / e-detectors preserves finite-sample `ARL_0` guarantees while catching multi-bit patterns.
   - *Source*: https://csrc.nist.gov/pubs/sp/800/90/b/final

5. **Synchronized microcontroller perturbation harness for conditioned QRNGs**
   - *Why it matters now*: Conditioned commercial QRNGs hide subtle raw drift behind cryptographic extractors unless supply-voltage droop, temperature slew, or optical saturation drops raw min-entropy below the conditioner's extraction rate or trips internal health flags; correlating external fault-injection timestamps with `StreamingAuditor` logs enables reproducible black-box fail-stop testing.
   - *Source*: https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-90B.pdf
