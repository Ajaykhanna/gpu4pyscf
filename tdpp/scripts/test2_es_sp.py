#!/usr/bin/env python
"""
Test 2 — Excited State Single Point + Forces (10 states)
=========================================================
Method : TDA / CAM-B3LYP / {basis}
Geometry: GS-optimized geometry from Test 1
Tasks  :
  (a) TDA single point — 10 excited states
  (b) Excited state forces (analytical TDA gradients) for all 10 states

Forces = -gradient.  Each state requires an independent Z-vector (CPKS) solve.

Usage:
  python test2_es_sp.py --basis 6-31g* --xyz results/6-31gs/gs_opt_6-31gs.xyz \
                        --output-dir results/6-31gs/
"""

import argparse
import os
import sys
import time

import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import (mol_from_xyz, save_json, header, timing_summary,
                    HARTREE2EV, BOHR2ANG)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--basis',      default='6-31g*')
    ap.add_argument('--xyz',        required=True,
                    help='Path to GS-optimized XYZ (from Test 1)')
    ap.add_argument('--output-dir', default='results')
    ap.add_argument('--nstates',    type=int, default=10)
    ap.add_argument('--conv-tol',   type=float, default=1e-10)
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    ngpu     = len(os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(','))
    basis_tag = args.basis.replace('*','s').replace('(','').replace(')','')
    nstates  = args.nstates

    header('Test 2: ES Single Point + Forces', args.basis, ngpu)
    print(f'  XYZ input  : {args.xyz}')
    print(f'  # states   : {nstates}')

    from gpu4pyscf.dft import rks

    mol = mol_from_xyz(args.xyz, args.basis)

    # ── Ground state SCF ─────────────────────────────────────────────────────
    print('\n[SCF] CAM-B3LYP ground state')
    mf = rks.RKS(mol, xc='camb3lyp')
    mf.conv_tol = args.conv_tol
    t0 = time.perf_counter()
    mf.kernel()
    t_scf = time.perf_counter() - t0
    print(f'  E_tot = {mf.e_tot:.10f} Eh  ({t_scf:.1f} s)')

    # ── TDA single point (10 states) ─────────────────────────────────────────
    print(f'\n[TDA] {nstates} excited states')
    td = mf.TDA().set(nstates=nstates)
    t0 = time.perf_counter()
    td.kernel()
    t_tda = time.perf_counter() - t0
    exc_ev = td.e * HARTREE2EV
    print(f'  Excitation energies (eV):')
    for i, e in enumerate(exc_ev, 1):
        print(f'    S{i}: {e:.6f} eV')
    print(f'  TDA done ({t_tda:.1f} s)')

    # ── Excited state forces for all nstates ─────────────────────────────────
    print(f'\n[FORCES] TDA analytical gradients → forces for states 1–{nstates}')
    print('  (Each state requires an independent CPKS/Z-vector solve)\n')

    force_data = {}
    t_grad_total = 0.0
    grad_norms   = []

    for state in range(1, nstates + 1):
        t0 = time.perf_counter()
        g_obj = td.Gradients()
        g_obj.state = state
        de = g_obj.kernel()            # gradient (Eh/Bohr)
        force = -de                    # force = -gradient
        t_s = time.perf_counter() - t0
        t_grad_total += t_s

        gnorm  = float(np.linalg.norm(de))
        fnorm  = float(np.linalg.norm(force))
        maxf   = float(np.max(np.abs(force)))
        grad_norms.append(gnorm)

        force_data[f'S{state}'] = {
            'excitation_ev':   float(exc_ev[state-1]),
            'gradient_norm':   gnorm,
            'force_norm':      fnorm,
            'max_force':       maxf,
            'gradient':        de.tolist(),
            'force':           force.tolist(),
            'time_s':          t_s,
        }
        np.save(os.path.join(args.output_dir,
                             f'es_force_S{state}_{basis_tag}.npy'), force)
        print(f'  S{state}: E={exc_ev[state-1]:.4f} eV  '
              f'|grad|={gnorm:.4e}  |force|={fnorm:.4e}  ({t_s:.1f} s)')

    # ── Summary ───────────────────────────────────────────────────────────────
    results = {
        'basis': args.basis,
        'ngpu': ngpu,
        'cuda_visible': os.environ.get('CUDA_VISIBLE_DEVICES', 'unset'),
        'xyz_source': args.xyz,
        'e_scf': float(mf.e_tot),
        'nstates': nstates,
        'excitation_energies_ev': exc_ev.tolist(),
        'gradient_norms': grad_norms,
        'forces': force_data,
        'timings': {
            'scf':        t_scf,
            'tda':        t_tda,
            'forces_all': t_grad_total,
        },
    }
    save_json(results, os.path.join(args.output_dir,
                                    f'test2_es_sp_{basis_tag}_{ngpu}gpu.json'))

    timing_summary([
        ('SCF',                   t_scf),
        ('TDA (10 states)',        t_tda),
        (f'Forces ({nstates} states)', t_grad_total),
        ('TOTAL', t_scf + t_tda + t_grad_total),
    ])

if __name__ == '__main__':
    main()
