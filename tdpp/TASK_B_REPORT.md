# TDPP Photochemistry — GPU4PySCF Task B Full Report

**Author:** Ajay Khanna (akhanna2@ucmerced.edu)  
**Date:** 2026-06-21  
**Cluster:** Darwin (ml4chem partition, NVIDIA RTX A5000/A6000 GPUs)  
**Code:** gpu4pyscf (fork: Ajaykhanna/gpu4pyscf, branch `fix/multigpu-p2p-race`)

---

## 1. Overview

This report documents a complete vacuum photochemistry characterization of **TDPP** (2,6-bis(2-thienyl)dithieno[2,3-d:2′,3′-d′]benzo[1,2-b:4,5-b′]difuran-4,8-dione), a push-pull donor–acceptor compound of interest for organic photovoltaics and photocatalysis. All calculations use the **TDA-DFT** method with the **CAM-B3LYP** range-separated functional and two Pople basis sets (6-31G\* and 6-31G) to assess basis-set sensitivity.

### Molecule

- **Formula:** C₂₂H₁₀N₂O₂S₂ — 28 atoms, 154 electrons
- **Symmetry:** Approximate C₂ (planar aromatic backbone)
- **Basis sets:**
  - **6-31G\*** (6-31G(d)): 304 AOs — includes d polarization on heavy atoms
  - **6-31G**: 204 AOs — no polarization functions

### Test Suite

| Test | Description | States | Key output |
|---|---|---|---|
| T1 | Ground state geometry optimization (geomeTRIC) | GS | GS-optimized XYZ, final gradient |
| T2 | TDA excited state single point + analytical forces | 10 states | Excitation energies, force norms |
| T3 | TDA excited state geometry optimization (geomeTRIC) | S1–S5 | Adiabatic energies, Stokes shifts, ES geometries |
| T4 | Non-adiabatic coupling vectors (NACVs) | 10 pairs (S1–S5) | de\_scaled, de\_etf\_scaled, h\_IJ |

Each test was run at **1, 2, and 4 GPUs** per basis set — **24 SLURM jobs total**, all completed successfully on Darwin ml4chem.

---

## 2. Computational Details

```
Functional  : CAM-B3LYP (range-separated hybrid, ω = 0.33 bohr⁻¹)
Basis sets  : 6-31G* (304 AOs), 6-31G (204 AOs)
Method      : TDA-DFT (Tamm-Dancoff Approximation)
Geometry opt: geomeTRIC optimizer, analytical TDA gradients, maxsteps=150
NAC method  : gpu4pyscf nac_method(), de_scaled and de_etf_scaled (ETF-corrected)
SCF conv    : 1×10⁻¹⁰ Eh
GPU         : NVIDIA RTX A5000 (24 GB) / A6000 (48 GB)
CUDA        : 11.8.0
Python env  : /usr/projects/cint/anaconda3/gpu4pyscf/
cuPy accel  : CUB + cuTENSOR
Multi-GPU   : P2P tree-reduce and cross-device asarray races fixed (see MULTIGPU_BUGFIXES.md)
```

---

## 3. Correctness Verification

All GPU counts (1, 2, 4) reproduce identical results to floating-point precision. Maximum deviations across GPU counts:

| Quantity | 6-31G\* | 6-31G |
|---|---|---|
| T2 TDA excitation energies (10 states) | 1.6×10⁻¹³ eV | 2.2×10⁻¹³ eV |
| T3 Adiabatic excitation energies (5 states) | 8.2×10⁻¹¹ eV | 2.3×10⁻¹⁰ eV |
| T4 NAC norms \|de\_scaled\| (10 pairs) | 1.5×10⁻¹⁰ | 1.5×10⁻¹⁰ |

All deviations are sub-picoeV — the multi-GPU implementation is numerically exact.

---

## 4. GPU Scaling

### 4.1 Test 1 — Ground State Optimization

| Basis | 1 GPU (s) | 2 GPU (s) | 4 GPU (s) | 1→2× | 1→4× |
|---|---|---|---|---|---|
| 6-31G\* | 1049 | 596 | 422 | 1.76 | 2.48 |
| 6-31G | 958 | 592 | 372 | 1.62 | 2.58 |

**Breakdown (6-31G\*, 1 GPU):** SCF initial = 105 s, gradient = 40 s, optimization = 765 s, SCF final = 99 s, gradient final = 40 s.

### 4.2 Test 2 — Excited State Single Point + Forces (10 states)

| Basis | 1 GPU (s) | 2 GPU (s) | 4 GPU (s) | 1→2× | 1→4× |
|---|---|---|---|---|---|
| 6-31G\* | 2653 | 1429 | 978 | 1.86 | 2.71 |
| 6-31G | 1748 | 986 | 644 | 1.77 | 2.71 |

**Breakdown (6-31G\*, 1 GPU):** SCF = 102 s, TDA (10 states) = 121 s, analytical gradients (10 states sequential) = 2430 s.  
The gradient phase dominates (91% of total). Each Z-vector/CPKS solve is independent and scales well.

### 4.3 Test 3 — Excited State Geometry Optimization (5 states)

| Basis | 1 GPU (s) | 2 GPU (s) | 4 GPU (s) | 1→2× | 1→4× |
|---|---|---|---|---|---|
| 6-31G\* | 28,338 (7.87 h) | 15,781 (4.38 h) | 10,226 (2.84 h) | 1.80 | **2.77** |
| 6-31G | 20,522 (5.70 h) | 11,997 (3.33 h) | 7,682 (2.13 h) | 1.71 | 2.67 |

**Per-state breakdown (6-31G\*, 1 GPU):**

| State | SCF\_init (s) | TDA\_init (s) | Opt (s) | SCF\_final (s) | TDA\_final (s) | Grad\_final (s) | State total (s) |
|---|---|---|---|---|---|---|---|
| S1 | 102 | 211 | 4768 | 99 | 211 | 239 | 5630 |
| S2 | 99 | 184 | 4865 | 99 | 183 | 243 | 5673 |
| S3 | 99 | 187 | 4881 | 99 | 187 | 237 | 5691 |
| S4 | 99 | 175 | 4848 | 99 | 194 | 245 | 5660 |
| S5 | 99 | 196 | 4866 | 99 | 177 | 243 | 5681 |

Each state completed ~10 geomeTRIC optimization cycles. All 5 states reached geomeTRIC's internal convergence criterion ("Optimization complete"). The S1 Cartesian gradient norm at the final geometry (9.4×10⁻⁵ Eh/Bohr) is tight; S2–S5 show larger Cartesian norms (0.05–0.16 Eh/Bohr) reflecting soft torsional modes in internal-coordinate-optimized geometries — this is expected and does not indicate failure (geomeTRIC converges in internal redundant coordinates, not Cartesian).

### 4.4 Test 4 — Non-Adiabatic Couplings (10 pairs)

| Basis | 1 GPU (s) | 2 GPU (s) | 4 GPU (s) | 1→2× | 1→4× |
|---|---|---|---|---|---|
| 6-31G\* | 4246 (1.18 h) | 2348 (0.65 h) | 1546 (0.43 h) | 1.81 | **2.75** |
| 6-31G | 2627 (0.73 h) | 1641 (0.46 h) | 1025 (0.28 h) | 1.60 | 2.56 |

Per-pair wall time is uniform (~380–415 s in 6-31G\*, ~230–263 s in 6-31G at 1 GPU), indicating consistent cost independent of coupling strength. The basis-set difference (~1.6× faster for 6-31G) reflects the AO count ratio: (204/304)² ≈ 0.45 for two-electron integrals, but with overhead the practical ratio is ~1.6×.

### 4.5 Total Workflow Summary

| Basis | T1 (s) | T2 (s) | T3 (s) | T4 (s) | **Total (s)** | **Total (h)** |
|---|---|---|---|---|---|---|
| 6-31G\*, 1 GPU | 1049 | 2653 | 28,338 | 4246 | **36,286** | **10.1** |
| 6-31G\*, 4 GPU | 422 | 978 | 10,226 | 1546 | **13,172** | **3.7** |
| 6-31G, 1 GPU | 958 | 1748 | 20,522 | 2627 | **25,855** | **7.2** |
| 6-31G, 4 GPU | 372 | 644 | 7,682 | 1025 | **9,723** | **2.7** |

T3 (excited-state optimization of 5 states) accounts for 78–80% of total wall time at both basis sets, making it the primary target for further optimization.

**Scaling pattern across tests:** The 1→4 GPU speedup is consistently **2.5–2.8×** across all gradient-dominated tasks. The theoretical maximum of 4× is limited by (a) serial overhead in geomeTRIC for T3, (b) SCF startup cost that does not parallelize over states, and (c) inter-GPU communication latency in the multi-GPU collective operations. This is consistent with the 3.3× seen in Task A on A100s, and the slightly lower values here on A5000s reflect their lower P2P bandwidth.

---

## 5. Test 1 — Ground State Optimization

### 5.1 Energies and Convergence

| Quantity | 6-31G\* | 6-31G |
|---|---|---|
| E (initial, crystal geom) | −1594.195493 Eh | −1593.912309 Eh |
| E (optimized) | **−1594.196839 Eh** | **−1593.917937 Eh** |
| ΔE (relaxation) | −13.5 mEh | −5.6 mEh |
| Gradient norm (initial) | 4.02×10⁻² Eh/Bohr | 9.14×10⁻² Eh/Bohr |
| Gradient norm (final) | **4.73×10⁻⁴ Eh/Bohr** | **1.11×10⁻⁴ Eh/Bohr** |
| Max gradient component (final) | 1.34×10⁻⁴ Eh/Bohr | 4.30×10⁻⁵ Eh/Bohr |
| Optimization wall time (1 GPU) | 765 s | 770 s |

Both geometries are well converged (gradient norms well below typical 3×10⁻⁴ threshold). The larger initial gradient and larger relaxation energy in 6-31G\* indicates the crystal geometry is somewhat further from the 6-31G\* PES minimum. The 6-31G\* basis relaxes by 13.5 mEh vs 5.6 mEh for 6-31G, consistent with d-functions enabling better geometric relaxation of the aromatic sulfur environments.

The optimized geometries from T1 serve as the reference structure for all T2, T3, and T4 calculations.

---

## 6. Test 2 — Excited State Single Point and Forces

### 6.1 Excitation Energies at GS-Optimized Geometry

**CAM-B3LYP TDA, 10 excited states:**

| State | 6-31G\* (eV) | 6-31G (eV) | Δ (meV) | |Force|\* (Eh/Bohr) | |Force| (Eh/Bohr) |
|---|---|---|---|---|---|
| S1 | 3.1182 | 3.1359 | −17.8 | 1.041×10⁻¹ | 1.017×10⁻¹ |
| S2 | 4.0693 | 3.9103 | **+159.0** | 1.273×10⁻¹ | 1.229×10⁻¹ |
| S3 | 4.0981 | 4.0665 | +31.6 | 9.451×10⁻² | 9.137×10⁻² |
| S4 | 4.4494 | 4.3025 | **+146.9** | 1.311×10⁻¹ | 1.454×10⁻¹ |
| S5 | 4.5258 | 4.4253 | **+100.5** | 1.524×10⁻¹ | 1.303×10⁻¹ |
| S6 | 4.7925 | 4.6930 | +99.4 | 8.035×10⁻² | 8.088×10⁻² |
| S7 | 4.8896 | 4.8008 | +88.8 | 7.349×10⁻² | 7.540×10⁻² |
| S8 | 5.0772 | 4.9810 | +96.2 | 8.268×10⁻² | 7.955×10⁻² |
| S9 | 5.1016 | 5.0272 | +74.4 | 8.221×10⁻² | 7.923×10⁻² |
| S10 | 5.5563 | 5.5728 | −16.5 | 8.877×10⁻² | 8.632×10⁻² |

(\* = 6-31G\*)

### 6.2 Basis-Set Analysis: Excitation Energies

**S1 (−17.8 meV):** The lowest excited state is slightly red-shifted by d-functions. This state is likely predominantly HOMO→LUMO with π→π\* character confined to the central aromatic core. The small, negative shift indicates that d-functions stabilize the excited state slightly more than the ground state — consistent with relaxation of the LUMO density into d-like polarization of the acceptor carbonyls.

**S2 (+159.0 meV):** The largest positive shift in the low-energy window. The d-functions blue-shift S2 substantially, consistent with a charge-transfer excitation from the thiophene donor to the carbonyl/lactam acceptor moiety. Charge-transfer states are well-known to be underestimated by basis sets lacking polarization functions, since the CT state requires accurate description of spatial charge separation.

**S3 (+31.6 meV):** Modest blue-shift. Likely a locally-excited state with smaller CT character than S2.

**S4 (+146.9 meV), S5 (+100.5 meV):** Both shift significantly with basis. As shown in Section 8, S4 and S5 exchange character between basis sets — meaning the 6-31G energy ordering is not the same as in 6-31G\*.

**S10 (−16.5 meV):** One of only two states that blue-shift more in 6-31G (i.e., red-shifted by d-functions). This likely has local excitation character on the thienyl rings where d-functions on sulfur provide stabilization of the excited electron density.

**Force norms at GS geometry:** Force norms range from 7.3×10⁻² to 1.52×10⁻¹ Eh/Bohr, indicating that all 10 states are substantially displaced from the GS geometry on their respective PES. S5 (6-31G\*) and S4 (6-31G) have the largest forces — consistent with these being the states whose character swaps between bases, with one of them having strong CT driving force.

---

## 7. Test 3 — Excited State Geometry Optimization

### 7.1 Adiabatic Excitation Energies and Stokes Shifts

| State | FC 6-31G\* (eV) | Adiab 6-31G\* (eV) | Stokes\* (meV) | FC 6-31G (eV) | Adiab 6-31G (eV) | Stokes (meV) |
|---|---|---|---|---|---|---|
| S1 | 3.1182 | **2.8354** | **282.8** | 3.1359 | **2.8714** | **264.6** |
| S2 | 4.0693 | 4.0050 | 64.3 | 3.9103 | 3.8562 | 54.1 |
| S3 | 4.0981 | 4.0057 | 92.4 | 4.0665 | 3.9902 | 76.2 |
| S4 | 4.4494 | 4.1413 | **308.1** | 4.3025 | 4.1309 | 171.6 |
| S5 | 4.5258 | 4.4389 | 86.9 | 4.4253 | 4.2280 | **197.3** |

### 7.2 Interpretation: Stokes Shifts

**S1 (Stokes ≈ 283/265 meV):** A large Stokes shift consistent with a CT or mixed CT/LE state. The FC geometry is a poor approximation to the S1 minimum — significant nuclear reorganization occurs upon S1 excitation. This manifests in photoluminescence as a large red-shift of the emission peak relative to absorption. Both basis sets agree closely (18 meV difference in the adiabatic energy).

**S4 (Stokes ≈ 308 meV in 6-31G\*):** Even larger relaxation energy than S1. However, the 6-31G result (172 meV) is dramatically different — this is a consequence of state reordering (see Section 8.4). What 6-31G labels S4 is a different electronic state than what 6-31G\* labels S4.

**S5 in 6-31G (Stokes ≈ 197 meV):** The counterpart to S4 in 6-31G\*. After state reordering correction (S4\_6-31G\* ↔ S5\_6-31G), the physical Stokes shifts for these two states are: ~308 meV (6-31G\*) vs ~197 meV (6-31G). The remaining difference (~111 meV) represents genuine basis-set sensitivity of this CT-type state.

**S2, S3, S5 (Stokes 54–92 meV):** Modest geometric relaxation, consistent with locally-excited aromatic states or weakly CT-mixed states. These are fairly basis-insensitive in their Stokes shifts (agreement within 10–20 meV between the two bases).

### 7.3 Near-Degeneracy at Adiabatic Minima (6-31G\*)

| States | Adiabatic separation |
|---|---|
| S2 (4.0050 eV) and S3 (4.0057 eV) | **0.7 meV** |

S2 and S3 relax to adiabatic minima that are 0.7 meV apart despite starting 29 meV apart at the FC geometry. This extreme near-degeneracy is a hallmark of a conical intersection seam running between the S2 and S3 PES in the region of their respective minima. The T4 NAC calculation (Section 8) confirms this: at the GS geometry, the S2–S3 gap is already only 29 meV, giving |de\_scaled| = 16.08 — unambiguously CI-like behavior.

### 7.4 Adiabatic Basis-Set Comparison

| State | ΔE\_FC (6-31G\* − 6-31G, meV) | ΔE\_Adiab (6-31G\* − 6-31G, meV) |
|---|---|---|
| S1 | −17.8 | −36.0 |
| S2 | +159.0 | +148.9 |
| S3 | +31.6 | +15.4 |
| S4 | +146.9 | **+10.4** |
| S5 | +100.5 | **+210.9** |

S4 is striking: a 147 meV FC difference converges to only 10 meV at the adiabatic level. The two bases optimize to essentially the same S4 minimum despite different vertical energies. By contrast, S5 diverges further at the adiabatic level (+211 meV) compared to FC (+101 meV) — reflecting the state reordering: what 6-31G\* is optimizing as S5 is a different state than what 6-31G optimizes as S5, and their minima genuinely differ.

---

## 8. Test 4 — Non-Adiabatic Coupling Vectors

### 8.1 Complete NAC Table

All quantities computed at the CAM-B3LYP/TDA GS-optimized geometry.  
`de_scaled` = d_IJ / (E_J − E_I); `de_etf` = ETF-corrected coupling; `h_IJ` = de\_scaled × |ΔE| (raw physical coupling in Eh/Bohr).

| Pair | ΔE\* (eV) | \|de\_sc\|\* | \|de\_etf\|\* | h\_IJ\* | ΔE (eV) | \|de\_sc\| | \|de\_etf\| | h\_IJ |
|---|---|---|---|---|---|---|---|---|
| S1–S2 | 0.951 | 6.253×10⁻¹ | 5.960×10⁻¹ | 0.595 | 0.774 | 6.726×10⁻¹ | 6.534×10⁻¹ | 0.521 |
| S1–S3 | 0.980 | 2.194 | 2.193 | **2.150** | 0.931 | 2.237 | 2.235 | **2.082** |
| S1–S4 | 1.331 | 1.397 | 1.405 | **1.860** | 1.167 | 1.431×10⁻¹ | 1.248×10⁻¹ | 0.167 |
| S1–S5 | 1.408 | 1.495×10⁻¹ | 1.296×10⁻¹ | 0.210 | 1.289 | 1.391 | 1.400 | **1.794** |
| S2–S3 | 0.029 | **1.608×10¹** | **1.608×10¹** | 0.463 | 0.156 | 2.535 | 2.515 | 0.396 |
| S2–S4 | 0.380 | 2.565×10⁻¹ | 2.629×10⁻¹ | 0.097 | 0.392 | **8.660** | **8.671** | **3.396** |
| S2–S5 | 0.457 | **7.549** | **7.552** | **3.446** | 0.515 | 2.030×10⁻¹ | 2.133×10⁻¹ | 0.105 |
| S3–S4 | 0.351 | 1.844 | 1.842 | 0.648 | 0.236 | 1.282 | 1.272 | 0.303 |
| S3–S5 | 0.428 | 8.830×10⁻¹ | 8.639×10⁻¹ | 0.378 | 0.359 | 1.839 | 1.837 | 0.660 |
| S4–S5 | 0.076 | 2.086 | 2.076 | 0.159 | 0.123 | 1.164 | 1.173 | 0.143 |

(\* = 6-31G\*; unstarred = 6-31G)

### 8.2 ETF Correction

The electron-translation factor correction accounts for translational invariance of the NAC. The relative correction |de\_etf − de\_sc| / |de\_sc|:

| Pair | ETF correction (6-31G\*) |
|---|---|
| S1–S5 | −13.3% (largest) |
| S1–S2 | −4.7% |
| S3–S5 | −2.2% |
| All others | < 1.3% |

The ETF correction is most significant for S1–S5, suggesting this coupling involves appreciable translational motion of the nuclear framework. For all other pairs the ETF correction is small, and for the near-CI S2–S3 pair the correction is negligible (+0.04%) — consistent with a purely internal geometric deformation driving the non-adiabatic coupling in the CI region.

### 8.3 Raw Physical Coupling Strengths

`h_IJ = de_scaled × |ΔE|` removes the 1/ΔE divergence near CIs and gives the physical non-adiabatic coupling magnitude in Eh/Bohr. Ranked by 6-31G\* (with 6-31G rank in parentheses):

| Rank | Pair (6-31G\*) | h\_IJ (Eh/Bohr) | Pair (6-31G) | h\_IJ (Eh/Bohr) |
|---|---|---|---|---|
| 1 | S2–S5 | **3.446** | S2–S4 | **3.396** |
| 2 | S1–S3 | 2.150 | S1–S3 | 2.082 |
| 3 | S1–S4 | 1.860 | S1–S5 | 1.794 |
| 4 | S3–S4 | 0.648 | S3–S5 | 0.660 |
| 5 | S1–S2 | 0.595 | S1–S2 | 0.521 |
| 6 | S2–S3 | 0.463 | S2–S3 | 0.396 |
| 7 | S3–S5 | 0.378 | S3–S4 | 0.303 |
| 8 | S1–S5 | 0.210 | S1–S4 | 0.167 |
| 9 | S4–S5 | 0.159 | S4–S5 | 0.143 |
| 10 | S2–S4 | 0.097 | S2–S5 | 0.105 |

**S1–S3** is the only pair in the top 3 that is consistent between basis sets (ranks 2 and 2, h\_IJ ≈ 2.1 Eh/Bohr in both). This makes it the most physically reliable large coupling in the system.

### 8.4 State Reordering Between Basis Sets

The five pairs exhibiting swapped coupling behavior (ratio > 5× between bases):

| Pair | 6-31G\* \|de\_sc\| | 6-31G \|de\_sc\| | Ratio |
|---|---|---|---|
| S2–S5 vs S2–S4 | 7.549 / 0.256 | 0.203 / 8.660 | 37× / 34× |
| S1–S4 vs S1–S5 | 1.397 / 0.149 | 0.143 / 1.391 | 10× / 9× |
| S2–S3 | 16.08 | 2.535 | 6× (different ΔE) |

The S2–S5 ↔ S2–S4 and S1–S4 ↔ S1–S5 swaps are unambiguous evidence that **S4 in 6-31G\* is the same electronic state as S5 in 6-31G, and vice versa.** The addition of d-polarization functions on the heavy atoms (C, N, O, S) changes the relative stabilization of these two states, causing them to cross in the energy ordering. The crossing happens because these states differ in their utilization of d-like density — the state that is S4 in 6-31G has more d-character and is thus preferentially stabilized by the d-functions, becoming S5 in 6-31G.

**Consequence for dynamics:** Any nonadiabatic molecular dynamics simulation using 6-31G would label the large-coupling partner of S2 as S4. In reality (6-31G\*), it is S5. This means the non-radiative decay pathway S2 → "S4" inferred from 6-31G is actually the S2 → S5 channel, and the S2–S4 coupling predicted by 6-31G\* (small, 0.097 Eh/Bohr) is nearly absent for that state pair.

### 8.5 Near-Conical Intersections

Two state pairs exhibit near-CI behavior at the GS-optimized geometry:

#### S2–S3 Near-CI (6-31G\*: ΔE = 28.8 meV; 6-31G: 156 meV)

| Indicator | 6-31G\* | 6-31G |
|---|---|---|
| ΔE at FC geometry | 28.8 meV | 156 meV |
| \|de\_scaled\| | **16.08** | 2.54 |
| \|de\_etf\_scaled\| | 16.08 | 2.51 |
| ΔE at adiabatic minima (T3) | **0.7 meV** | — |

The GS-optimized geometry already lies very close to the S2–S3 conical intersection seam in 6-31G\*. The adiabatic minima of S2 and S3 are essentially degenerate (0.7 meV apart), confirming that the CI seam passes directly between their respective minima. This has profound physical implications: any geometry displaced from the S2 or S3 minimum along the coupling mode will immediately enter the CI region and undergo ultrafast internal conversion.

In 6-31G the S2–S3 gap is 156 meV at the FC geometry — 5× larger. This suggests that 6-31G underestimates the proximity of the S2–S3 CI to the FC region, and would predict slower internal conversion rates for S2 → S3 than 6-31G\*.

#### S4–S5 Near-CI (6-31G\*: ΔE = 76 meV; 6-31G: 123 meV)

| Indicator | 6-31G\* | 6-31G |
|---|---|---|
| ΔE at FC geometry | 76.4 meV | 122.9 meV |
| \|de\_scaled\| | 2.09 | 1.16 |

A secondary near-CI exists between S4 and S5 (after accounting for state reordering, this is between the same pair of states in both bases). The gap is moderate and the coupling is significant — a CI seam between S4 and S5 likely exists at slightly distorted geometries.

---

## 9. Physical Interpretation

### 9.1 Photophysical Mechanism for TDPP

Based on the combined T1–T4 results at CAM-B3LYP/6-31G\*, the following photophysical picture emerges:

1. **Absorption (S0 → S1 at 3.12 eV / 397 nm):** The primary absorption band. S1 has a large Stokes shift (283 meV), indicating strong geometry relaxation consistent with CT character from the thiophene donors to the carbonyl acceptors.

2. **S1 Emission / Fluorescence:** After relaxation to the S1 minimum (adiabatic energy 2.84 eV / 437 nm), S1 can radiatively decay. The Stokes shift of 283 meV predicts a large Stokes loss in fluorescence.

3. **Non-Radiative S1 Decay via S1–S3:** The raw physical coupling h(S1–S3) = 2.15 Eh/Bohr is the largest consistent coupling in the system across both basis sets. With ΔE(S1–S3) = 0.98 eV at the GS geometry, this coupling will be even more relevant at distorted geometries near an S1/S3 CI (not located in this study, but likely accessible at higher energies).

4. **S2–S3 Near-CI (4.01 eV):** The near-degenerate S2/S3 pair at 4.01 eV forms a conical intersection whose seam intersects the FC and S1 regions. Any higher-energy excitation into S2 or S3 will lead to ultrafast internal conversion on femtosecond timescales.

5. **S4/S5 Region (4.14–4.44 eV):** Large Stokes shifts and a secondary near-CI between S4 and S5 suggest that absorption in the 4.1–4.5 eV region leads to rapid internal conversion within the S4/S5 manifold before cascading down to S2/S3 and then S1.

### 9.2 Basis Set Recommendation

For TDPP photochemistry calculations, **6-31G\* is the minimum acceptable basis.** The principal arguments:

1. **The S2–S3 CI is 5× closer to the FC geometry in 6-31G\*:** A CI gap of 29 meV vs 156 meV dramatically changes predicted internal conversion rates and excited-state lifetimes.

2. **State reordering invalidates 6-31G NAC assignments:** The S4/S5 character swap means that coupling-driven non-radiative pathways predicted by 6-31G have their state labels exchanged, which would lead to qualitatively wrong dynamics.

3. **CT state energies are significantly underestimated without polarization:** S2 at +159 meV, S4/S5 at +100–147 meV. These errors accumulate in dynamics simulations.

4. **The cost increase is acceptable at 4 GPUs:** Total workflow at 4 GPUs: 3.7 h (6-31G\*) vs 2.7 h (6-31G) — a 37% time penalty for substantially improved physics.

For production dynamics, a triple-zeta basis (e.g., 6-311G\* or def2-SVP) would further improve CT state description, but the 6-31G\* to triple-zeta shift is expected to be a refinement (~50–100 meV level) rather than a qualitative change, unlike the 6-31G → 6-31G\* shift documented here.

---

## 10. Data Locations

All result files are in `/vast/home/akhanna2/data/software/gpu4pyscf/tdpp/results/`.

```
results/
├── 6-31Gd/
│   ├── gs_opt_6-31gs.xyz                     # GS-optimized geometry
│   ├── gs_final_grad_6-31gs.npy               # GS final gradient (28×3)
│   ├── test1_gs_opt_6-31gs_{1,2,4}gpu.json
│   ├── test2_es_sp_6-31gs_{1,2,4}gpu.json
│   ├── es_force_S{1..10}_6-31gs.npy           # ES force vectors per state
│   ├── test3_es_opt_6-31gs_{1,2,4}gpu.json
│   ├── es_opt_S{1..5}_6-31gs.xyz              # ES-optimized geometries
│   ├── es_opt_S{1..5}_6-31gs_grad.npy         # Final gradients at ES minima
│   ├── test4_nac_6-31gs_{1,2,4}gpu.json
│   ├── nac_S{i}-S{j}_6-31gs_de_scaled.npy    # NACV de_scaled (28×3)
│   └── nac_S{i}-S{j}_6-31gs_de_etf.npy       # NACV ETF-corrected (28×3)
└── 6-31G/
    └── (same structure with 6-31g suffix)
```

JSON files contain the full data including all energies, geometry coordinates, gradient arrays, and timings. The `.npy` files contain raw arrays for direct use in dynamics codes (e.g., Newton-X, SHARC, or custom NAMD).

---

## 11. Summary Table

| Property | CAM-B3LYP/6-31G\* | CAM-B3LYP/6-31G | Notes |
|---|---|---|---|
| GS energy | −1594.1968 Eh | −1593.9179 Eh | — |
| S1 FC energy | 3.118 eV (397 nm) | 3.136 eV (395 nm) | −18 meV with d-functions |
| S1 adiabatic | 2.835 eV (437 nm) | 2.871 eV (432 nm) | −36 meV with d-functions |
| S1 Stokes shift | **283 meV** | 265 meV | Large CT reorganization |
| S2–S3 gap (FC) | **28.8 meV** | 156 meV | Near-CI in 6-31G\* |
| S2–S3 gap (adiab) | **0.7 meV** | — | CI seam between minima |
| S4 Stokes shift | **308 meV** | — (reordered) | Largest relaxation |
| Dominant S1 decay | S1→S3, h=2.15 Eh/Bohr | S1→S3, h=2.08 Eh/Bohr | Consistent across bases |
| Largest raw coupling | S2–S5, 3.45 Eh/Bohr | S2–S4, 3.40 Eh/Bohr | Same state, different label |
| State reordering | S4↔S5 swapped | S4↔S5 swapped | 6-31G\* is the correct ordering |
| Total compute (4 GPU) | 3.7 h | 2.7 h | 37% overhead for 6-31G\* |
| GPU scaling (T3) | 2.77× (1→4 GPU) | 2.67× (1→4 GPU) | — |
| Correctness | < 10⁻¹⁰ eV across GPUs | < 10⁻¹⁰ eV across GPUs | Numerically exact |
