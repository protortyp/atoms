# NIST SRSW Periodic SPC/E Water Reference Configurations

- **10 Å Reference Page:** https://www.nist.gov/mml/csd/chemical-informatics-group/spce-water-reference-calculations-cuboid-cell-10a-cutoff
- **9 Å Reference Page:** https://www.nist.gov/mml/csd/chemical-informatics-group/spce-water-reference-calculations-9a-cutoff
- **Archive URL:** https://www.nist.gov/document/spcesampleconfigurations-targz
- **Archive:** `spce_sample_configurations.tar.gz` (`110,516` bytes, SHA-256 `f9e969b45299b8c20c657fefef63f08f445c683781ad1a0f4b63470337e42b42`)
- **Downloaded:** `2026-11-24`
- **Units & Model:** Coordinates and box dimensions in Å (converted to nm via `× 0.1`), wrapped per atom so molecules may straddle periodic boundaries (`r_OH = 1.0 Å`, `theta_HOH = 109.47°`). Oxygen LJ: `sigma = 3.16555789 Å` (`0.316555789 nm`), `eps/kB = 78.19743111 K`; charges `q_H = +0.42380 e`, `q_O = -0.84760 e`; Ewald `alpha = 5.6 / L`, spherical `|n|^2 <= 26`, tin-foil BC.
- **CODATA 2010 Constants:** `kB = 1.3806488e-23 J/K`, `NA = 6.02214129e23 mol^-1`, `e = 1.602176565e-19 C`, `eps0 = 8.854187817e-12 C^2/(J*m)` (`kB*NA/1000 = 0.008314462145469 kJ/(mol*K)`, `ke_NIST = 138.9354578390845 kJ*nm/(mol*e^2)`).

| File | Molecules ($M$) | Atoms ($3M$) | Box ($L_x, L_y, L_z$, Å) | Bytes | SHA-256 |
|---|---|---|---|---|---|
| `metadata.README` | — | — | — | 685 | `f496c9bfb71ec0215aad386da359cc6986029c2d47be14e3ef1a83fb0b0c8e5b` |
| `spce_sample_config_periodic1.txt` | 100 | 300 | `20.0, 20.0, 20.0` | 25894 | `a2b01a73b918444cd9a6a47895999924bb87b45b9315cf836710d7d5e2d840d6` |
| `spce_sample_config_periodic2.txt` | 200 | 600 | `20.0, 20.0, 20.0` | 51694 | `a52db516d5c8450f08cc71d220bfda26b4936596ba17210dd04297421da8238b` |
| `spce_sample_config_periodic3.txt` | 300 | 900 | `20.0, 20.0, 20.0` | 77494 | `5d89c3e07199c2fffff11076b35f5b40d3dce20e2dbad128719216634b0bcf92` |
| `spce_sample_config_periodic4.txt` | 750 | 2250 | `30.0, 30.0, 30.0` | 193594 | `095a4ee6a64f281ebc0b77374e410e7dc2338e6bd0963643f74001b2946e68ee` |
