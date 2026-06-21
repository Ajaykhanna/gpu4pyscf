# TDPP GPU4PySCF Testing — Session Status Document

**Last updated:** 2026-06-21  
**Working directory:** `/vast/home/akhanna2/data/software/gpu4pyscf/`  
**Author:** Ajay Khanna (akhanna2@ucmerced.edu)

---

## Molecule: TDPP

28 atoms — 2S, 2O, 2N, 12C, 10H  
A push-pull donor-acceptor compound with two sulfur-containing heterocycles.

```
Basis          AOs    Electrons
def2-tzvp      680    154
6-31G(d)/6-31G*  304    154
6-31G            204    154
```

---

## Task A — Multi-GPU Benchmark (COMPLETE — ALL PASSED)

**Completed:** 2026-06-19 12:56 MDT  
**Result:** Correctness PASS, scaling verified on TDPP (PBE0/def2-tzvp, 680 AOs).

### Run summary

| Run | GPU count | States | Status | Total time |
|---|---|---|---|---|
| 1 | 1 | 5 | PASS | 3536 s |
| 2 | 2 | 5 | PASS | 1768 s |
| 3 | 4 | 5 | PASS | 1063 s |
| 4 | 4 | 20 | PASS (stress) | 990 s |

### Correctness (1/2/4 GPU vs 1-GPU reference)

| Quantity | Max deviation |
|---|---|
| SCF E_tot | < 1e-12 Eh |
| TDA energies (5 states) | < 5e-13 eV |
| NAC ‖de_scaled‖ (standard) | < 3e-10 |
| NAC ‖de_scaled‖ (RIS) | < 2e-11 |
| NAC ‖de_scaled‖ (ris_zvec) | < 9e-12 |

### TDPP excitation energies (PBE0/def2-tzvp, 5 states)
**TDA:** 2.8424, 3.5749, 3.5929, 3.8070, 4.0382 eV  
**RIS:** 2.8407, 3.5329, 3.5745, 3.8079, 3.9717 eV

### Scaling results

| Stage | 1 GPU (s) | 2 GPU (s) | 4 GPU (s) | 1→2× | 1→4× |
|---|---|---|---|---|---|
| SCF | 408.8 | 150.3 | 114.3 | 2.72 | 3.58 |
| TDA (5 states) | 816.1 | 421.5 | 230.2 | 1.94 | 3.55 |
| NAC standard | 1298.8 | 677.3 | 395.3 | 1.92 | 3.29 |
| TDA-RIS | 2.4 | 1.2 | 1.1 | 2.04 | 2.10 |
| NAC-RIS | 708.5 | 354.3 | 219.3 | 2.00 | 3.23 |
| NAC-RIS ris_zvec | 301.7 | 163.4 | 102.8 | 1.85 | 2.93 |
| **TOTAL** | **3536** | **1768** | **1063** | **2.00** | **3.33** |

### Stress test: 4 GPU, 20 states — PASSED

| Stage | Time (s) |
|---|---|
| SCF | 114.3 |
| TDA (20 states) | 176.6 |
| NAC standard | 387.9 |
| TDA-RIS | 1.7 |
| NAC-RIS | 213.9 |
| NAC-RIS ris_zvec | 95.3 |
| **TOTAL** | **989.8** |

No crashes. Bug 1 + Bug 2 fixes confirmed stable under large Davidson subspace (20 states).

---

## Task B — Vacuum Calculations (**ALL COMPLETE — 2026-06-21**)

**24 SLURM jobs completed.** Full report at `tdpp/TASK_B_REPORT.md`.

### Location
```
tdpp/
├── scripts/          ← Python computation scripts
│   ├── common.py
│   ├── test1_gs_opt.py
│   ├── test2_es_sp.py
│   ├── test3_es_opt.py
│   └── test4_nac.py
├── slurm/            ← 24 SLURM submission scripts
├── results/
│   ├── 6-31Gd/       ← All T1–T4 results, 6-31G*
│   └── 6-31G/        ← All T1–T4 results, 6-31G
└── TASK_B_REPORT.md  ← Full analysis report (402 lines)
```

---

## Task B Results Summary

### Correctness: PASS (all tests, both basis sets)

| Quantity | 6-31G* max Δ | 6-31G max Δ |
|---|---|---|
| T2 TDA energies (10 states, 1/2/4 GPU) | 1.6×10⁻¹³ eV | 2.2×10⁻¹³ eV |
| T3 Adiabatic energies (5 states) | 8.2×10⁻¹¹ eV | 2.3×10⁻¹⁰ eV |
| T4 NAC norms | 1.5×10⁻¹⁰ | 1.5×10⁻¹⁰ |

---

### GPU Scaling

| Test | Basis | 1 GPU (s) | 2 GPU (s) | 4 GPU (s) | 1→2× | 1→4× |
|---|---|---|---|---|---|---|
| T1 GS opt | 6-31G* | 1049 | 596 | 422 | 1.76 | 2.48 |
| T1 GS opt | 6-31G | 958 | 592 | 372 | 1.62 | 2.58 |
| T2 ES SP+F×10 | 6-31G* | 2653 | 1429 | 978 | 1.86 | 2.71 |
| T2 ES SP+F×10 | 6-31G | 1748 | 986 | 644 | 1.77 | 2.71 |
| T3 ES opt×5 | 6-31G* | 28,338 | 15,781 | 10,226 | 1.80 | 2.77 |
| T3 ES opt×5 | 6-31G | 20,522 | 11,997 | 7,682 | 1.71 | 2.67 |
| T4 NAC×10 | 6-31G* | 4246 | 2348 | 1546 | 1.81 | 2.75 |
| T4 NAC×10 | 6-31G | 2627 | 1641 | 1025 | 1.60 | 2.56 |

**Total workflow (T1+T2+T3+T4):**

| Basis | 1 GPU | 4 GPU |
|---|---|---|
| 6-31G* | 36,286 s (10.1 h) | 13,172 s (3.7 h) |
| 6-31G | 25,855 s (7.2 h) | 9,723 s (2.7 h) |

---

### Test 1 — Ground State Optimization

| Basis | E_initial (Eh) | E_final (Eh) | Grad norm (final) | Opt time 1GPU (s) |
|---|---|---|---|---|
| 6-31G* | −1594.195493 | −1594.196839 | 4.73×10⁻⁴ | 765 |
| 6-31G | −1593.912309 | −1593.917937 | 1.11×10⁻⁴ | 770 |

---

### Test 2 — TDA Excitation Energies and Forces at GS Geometry

| State | 6-31G* (eV) | 6-31G (eV) | Δ (meV) | |F|* (Eh/Bohr) | |F| (Eh/Bohr) |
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

---

### Test 3 — Excited State Geometry Optimization (Stokes Shifts)

| State | FC 6-31G* (eV) | Adiab 6-31G* (eV) | Stokes* (meV) | FC 6-31G (eV) | Adiab 6-31G (eV) | Stokes (meV) |
|---|---|---|---|---|---|---|
| S1 | 3.118 | 2.835 | **283** | 3.136 | 2.871 | 265 |
| S2 | 4.069 | 4.005 | 64 | 3.910 | 3.856 | 54 |
| S3 | 4.098 | 4.006 | 92 | 4.067 | 3.990 | 76 |
| S4 | 4.449 | 4.141 | **308** | 4.303 | 4.131 | 172 |
| S5 | 4.526 | 4.439 | 87 | 4.425 | 4.228 | **197** |

**S2/S3 near-CI:** adiabatic energies 4.0050 vs 4.0057 eV → **0.7 meV apart** (conical intersection seam between their minima).

---

### Test 4 — Non-Adiabatic Couplings

Full NAC table (|de_scaled| / |de_etf_scaled| / h_IJ = de_scaled × ΔE):

| Pair | ΔE* (eV) | \|de_sc\|* | h_IJ* | ΔE (eV) | \|de_sc\| | h_IJ |
|---|---|---|---|---|---|---|
| S1–S2 | 0.951 | 6.25×10⁻¹ | 0.595 | 0.774 | 6.73×10⁻¹ | 0.521 |
| S1–S3 | 0.980 | **2.194** | **2.150** | 0.931 | **2.237** | **2.082** |
| S1–S4 | 1.331 | 1.397 | **1.860** | 1.167 | 1.43×10⁻¹ | 0.167 |
| S1–S5 | 1.408 | 1.50×10⁻¹ | 0.210 | 1.289 | 1.391 | **1.794** |
| S2–S3 | 0.029 | **16.08** | 0.463 | 0.156 | 2.535 | 0.396 |
| S2–S4 | 0.380 | 2.56×10⁻¹ | 0.097 | 0.392 | **8.660** | **3.396** |
| S2–S5 | 0.457 | **7.549** | **3.446** | 0.515 | 2.03×10⁻¹ | 0.105 |
| S3–S4 | 0.351 | 1.844 | 0.648 | 0.236 | 1.282 | 0.303 |
| S3–S5 | 0.428 | 8.83×10⁻¹ | 0.378 | 0.359 | 1.839 | 0.660 |
| S4–S5 | 0.076 | 2.086 | 0.159 | 0.123 | 1.164 | 0.143 |

(\* = 6-31G\*)

---

## Key Physical Findings

### 1. S2–S3 Conical Intersection (near FC region)
- GS geometry gap: **28.8 meV** (6-31G\*) vs 156 meV (6-31G) — 5× closer in 6-31G\*
- |de_scaled| at GS geometry: **16.08** (6-31G\*), 2.54 (6-31G)
- Adiabatic minima only **0.7 meV apart** → CI seam runs between S2 and S3 minima
- ETF correction negligible (+0.04%) → purely internal geometric coupling mode

### 2. State Reordering: S4↔S5 Swap Between Bases
Polarization d-functions reorder S4 and S5. Evidence from NAC coupling swaps:

| Pair | 6-31G* |de_sc| | 6-31G |de_sc| | Ratio |
|---|---|---|---|
| S2–S5 (6-31G*) / S2–S4 (6-31G) | 7.549 / 0.256 | 0.203 / 8.660 | 37× |
| S1–S4 (6-31G*) / S1–S5 (6-31G) | 1.397 / 0.149 | 0.143 / 1.391 | 10× |

**Implication:** Nonadiabatic dynamics with 6-31G assigns large couplings to the wrong state labels. 6-31G\* is required for qualitatively correct coupling assignments.

### 3. Dominant Non-Radiative S1 Decay: S1→S3
Raw coupling h(S1–S3) = **2.15 Eh/Bohr (6-31G\*) / 2.08 Eh/Bohr (6-31G)** — consistent across both bases, the largest physically reliable coupling in the system. Primary predicted non-radiative decay route from S1.

### 4. Basis Set Recommendation
**6-31G\* is the minimum acceptable basis for TDPP photochemistry:**
- S2–S3 CI is 5× closer to FC geometry in 6-31G\*
- State reordering in 6-31G invalidates NAC labels for S4/S5
- CT state energies underestimated by 100–160 meV without polarization
- Cost penalty at 4 GPU: only 37% (3.7 h vs 2.7 h for full workflow)

---

## Environment

```bash
module load cuda/11.8.0
export CUPY_ACCELERATORS=cub,cutensor
# Partition: ml4chem; constraint: gpu1_model:NVIDIA_RTX_A6000|gpu1_model:NVIDIA_RTX_A5000
# GPU control via CUDA_VISIBLE_DEVICES (no --gres needed)
Python: /usr/projects/cint/anaconda3/gpu4pyscf/bin/python3
```

Installed package: `/usr/projects/cint/anaconda3/gpu4pyscf/lib/python3.11/site-packages/gpu4pyscf/`  
Both multi-GPU race bugs (Bug 1 + Bug 2) are fixed in this installed package.  
Source fixes committed to: `https://github.com/Ajaykhanna/gpu4pyscf` branch `fix/multigpu-p2p-race`
