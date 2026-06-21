#!/usr/bin/env python
"""
Test 4 — NAC Calculations (10 Excited-State Pairs)
===================================================
Method  : TDA / CAM-B3LYP / {basis}
Geometry: GS-optimized geometry from Test 1
Task    : Non-adiabatic coupling vectors (NACVs) for all pairs among
          the first 5 excited states.

Pairs (1-indexed, 5*(5-1)/2 = 10 total):
  (1,2) (1,3) (1,4) (1,5) (2,3) (2,4) (2,5) (3,4) (3,5) (4,5)

Both de_scaled and de_etf_scaled are saved.  de_etf_scaled includes
the electron-translation factor (ETF) correction for translational invariance.

Usage:
  python test4_nac.py --basis 6-31g* --xyz results/6-31gs/gs_opt_6-31gs.xyz \
                      --output-dir results/6-31gs/
"""

import argparse
import itertools
import os
import sys
import time

import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import (mol_from_xyz, save_json, header, timing_summary, HARTREE2EV)

NSTATES_DEFAULT = 5

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--basis',      default='6-31g*')
    ap.add_argument('--xyz',        required=True)
    ap.add_argument('--output-dir', default='results')
    ap.add_argument('--nstates',    type=int, default=NSTATES_DEFAULT,
                    help='Number of excited states (pairs: n*(n-1)/2)')
    ap.add_argument('--conv-tol',   type=float, default=1e-10)
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    ngpu      = len(os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(','))
    basis_tag = args.basis.replace('*','s').replace('(','').replace(')','')
    nstates   = args.nstates
    npairs    = nstates * (nstates - 1) // 2

    header('Test 4: NAC Vectors (Excited-State Pairs)', args.basis, ngpu)
    print(f'  States     : {nstates} excited states → {npairs} pairs')
    print(f'  XYZ input  : {args.xyz}')

    from gpu4pyscf.dft import rks

    mol = mol_from_xyz(args.xyz, args.basis)

    # ── Ground state SCF ─────────────────────────────────────────────────────
    print('\n[SCF] CAM-B3LYP ground state on optimized geometry')
    mf = rks.RKS(mol, xc='camb3lyp')
    mf.conv_tol = args.conv_tol
    t0 = time.perf_counter()
    mf.kernel()
    t_scf = time.perf_counter() - t0
    print(f'  E_tot = {mf.e_tot:.10f} Eh  ({t_scf:.1f} s)')

    # ── TDA (all needed states) ───────────────────────────────────────────────
    print(f'\n[TDA] {nstates} excited states')
    td = mf.TDA().set(nstates=nstates)
    t0 = time.perf_counter()
    td.kernel()
    t_tda = time.perf_counter() - t0
    exc_ev = td.e * HARTREE2EV
    for i, e in enumerate(exc_ev, 1):
        print(f'  S{i}: {e:.6f} eV')
    print(f'  ({t_tda:.1f} s)')

    # ── NAC for all pairs ────────────────────────────────────────────────────
    pairs = list(itertools.combinations(range(1, nstates + 1), 2))
    print(f'\n[NAC] Computing {len(pairs)} pairs: {pairs}\n')

    nac_results = {}
    t_nac_total = 0.0

    for (i, j) in pairs:
        label = f'S{i}-S{j}'
        t0 = time.perf_counter()
        nac_obj = td.nac_method()
        nac_obj.states = (i, j)
        nac_obj.kernel()
        t_pair = time.perf_counter() - t0
        t_nac_total += t_pair

        norm_scaled   = float(np.linalg.norm(nac_obj.de_scaled))
        norm_etf      = float(np.linalg.norm(nac_obj.de_etf_scaled))
        max_scaled    = float(np.max(np.abs(nac_obj.de_scaled)))

        nac_results[label] = {
            'states': [i, j],
            'de_scaled_norm':     norm_scaled,
            'de_etf_scaled_norm': norm_etf,
            'max_de_scaled':      max_scaled,
            'de_scaled':          nac_obj.de_scaled.tolist(),
            'de_etf_scaled':      nac_obj.de_etf_scaled.tolist(),
            'time_s':             t_pair,
        }

        # Save per-pair arrays
        np.save(os.path.join(args.output_dir,
                             f'nac_{label}_{basis_tag}_de_scaled.npy'),
                nac_obj.de_scaled)
        np.save(os.path.join(args.output_dir,
                             f'nac_{label}_{basis_tag}_de_etf.npy'),
                nac_obj.de_etf_scaled)

        print(f'  {label}: |de_scaled|={norm_scaled:.4e}  '
              f'|de_etf|={norm_etf:.4e}  ({t_pair:.1f} s)')

    # ── Save ─────────────────────────────────────────────────────────────────
    results = {
        'basis': args.basis,
        'ngpu': ngpu,
        'cuda_visible': os.environ.get('CUDA_VISIBLE_DEVICES', 'unset'),
        'xyz_source': args.xyz,
        'nstates': nstates,
        'excitation_energies_ev': exc_ev.tolist(),
        'pairs': [(i, j) for (i, j) in pairs],
        'nac': nac_results,
        'timings': {
            'scf': t_scf,
            'tda': t_tda,
            'nac_total': t_nac_total,
        },
    }
    save_json(results, os.path.join(args.output_dir,
                                    f'test4_nac_{basis_tag}_{ngpu}gpu.json'))

    # ── Summary table ─────────────────────────────────────────────────────────
    print(f'\n{"=" * 60}')
    print('  NAC SUMMARY')
    print(f'  {"Pair":<8} {"E_I (eV)":>10} {"E_J (eV)":>10} '
          f'{"ΔE (eV)":>8} {"|de_scaled|":>12} {"|de_etf|":>12}')
    print(f'  {"─"*8} {"─"*10} {"─"*10} {"─"*8} {"─"*12} {"─"*12}')
    for (i, j) in pairs:
        label = f'S{i}-S{j}'
        r = nac_results[label]
        dE = abs(exc_ev[j-1] - exc_ev[i-1])
        print(f'  {label:<8} {exc_ev[i-1]:>10.4f} {exc_ev[j-1]:>10.4f} '
              f'{dE:>8.4f} {r["de_scaled_norm"]:>12.4e} '
              f'{r["de_etf_scaled_norm"]:>12.4e}')

    timing_summary([
        ('SCF',               t_scf),
        ('TDA (5 states)',     t_tda),
        (f'NAC ({len(pairs)} pairs)', t_nac_total),
        ('TOTAL',             t_scf + t_tda + t_nac_total),
    ])

if __name__ == '__main__':
    main()
