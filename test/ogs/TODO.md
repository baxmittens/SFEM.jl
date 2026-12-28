# TODO

- [x] **Example1: Variante mit Entsättigung.** Example1 bleibt überall voll gesättigt und testet Richards deshalb nicht. `desat.prj` verwendet die Kurve `drift_desat` (bis −32,42 MPa) als Druckrandbedingung in Material 12; in SFEM `desaturation = true` in `example1.jl`. Ohne Dampfdiffusion (Gasphase in `04_1_media_aqu_liq.xml` weglassen) stimmen beide Codes überein.
- [ ] **Echte Strecken.** Material 12 ist ein etwa 3000 m breites Gebiet, keine Strecke. Die Variante prüft nur den Code. Für eine realistische Entsättigung fehlt die Lage der Strecken.
