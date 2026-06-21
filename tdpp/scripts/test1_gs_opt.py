#!/usr/bin/env python
"""
Test 1 — Ground State Optimization + Gradients
===============================================
Method : CAM-B3LYP / {basis}
Task   : Geometry optimization (geomeTRIC) + explicit final gradient

Both optimization AND gradient are produced in one run because geomeTRIC
drives optimization via analytic gradients.  We additionally compute and
print the gradient at the final geometry explicitly.

Usage:
  python test1_gs_opt.py --basis 6-31g*  --output-dir results/6-31gs/
  python test1_gs_opt.py --basis 6-31g   --output-dir results/6-31g/
"""

import argparse
import os
import sys
import time

import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import (TDPP_ATOM, make_mol, save_xyz, save_json,
                    header, timing_summary, HARTREE2EV, BOHR2ANG)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--basis',      default='6-31g*', help='Basis set')
    ap.add_argument('--output-dir', default='results', help='Output directory')
    ap.add_argument('--maxsteps',   type=int, default=200, help='Max opt steps')
    ap.add_argument('--conv-tol',   type=float, default=1e-10)
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    ngpu = len(os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(','))
    basis_tag = args.basis.replace('*', 's').replace('(', '').replace(')', '')

    header('Test 1: Ground State Optimization + Gradients', args.basis, ngpu)

    import pyscf
    from pyscf.geomopt import geometric_solver
    from gpu4pyscf.dft import rks

    # ── Initial gradient on unoptimized geometry ─────────────────────────────
    print('\n[STEP 1] Single-point gradient on initial (unoptimized) geometry')
    mol0 = make_mol(args.basis)
    mf0 = rks.RKS(mol0, xc='camb3lyp')
    mf0.conv_tol = args.conv_tol
    t0 = time.perf_counter()
    mf0.kernel()
    t_scf0 = time.perf_counter() - t0
    print(f'  Initial SCF E = {mf0.e_tot:.10f} Eh  ({t_scf0:.1f} s)')

    t0 = time.perf_counter()
    g0 = mf0.Gradients()
    de0 = g0.kernel()
    t_grad0 = time.perf_counter() - t0
    print(f'  Initial gradient norm = {np.linalg.norm(de0):.6e} Eh/Bohr  ({t_grad0:.1f} s)')

    # ── Geometry optimization ─────────────────────────────────────────────────
    print('\n[STEP 2] Geometry optimization (geomeTRIC, CAM-B3LYP)')
    mol_for_opt = make_mol(args.basis)
    mf_opt = rks.RKS(mol_for_opt, xc='camb3lyp')
    mf_opt.conv_tol = args.conv_tol

    t0 = time.perf_counter()
    mol_opt = geometric_solver.optimize(mf_opt, maxsteps=args.maxsteps)
    t_opt = time.perf_counter() - t0
    print(f'  Optimization done  ({t_opt:.1f} s)')

    # ── Final SCF + gradient on optimized geometry ────────────────────────────
    print('\n[STEP 3] Single-point gradient on optimized geometry (verification)')
    mf_final = rks.RKS(mol_opt, xc='camb3lyp')
    mf_final.conv_tol = args.conv_tol

    t0 = time.perf_counter()
    mf_final.kernel()
    t_scf_final = time.perf_counter() - t0
    print(f'  Final SCF E = {mf_final.e_tot:.10f} Eh  ({t_scf_final:.1f} s)')

    t0 = time.perf_counter()
    g_final = mf_final.Gradients()
    de_final = g_final.kernel()
    t_grad_final = time.perf_counter() - t0
    grad_norm_final = np.linalg.norm(de_final)
    print(f'  Final gradient norm = {grad_norm_final:.6e} Eh/Bohr  ({t_grad_final:.1f} s)')
    print(f'  Max gradient component = {np.max(np.abs(de_final)):.6e} Eh/Bohr')

    # ── Save outputs ──────────────────────────────────────────────────────────
    xyz_path = os.path.join(args.output_dir, f'gs_opt_{basis_tag}.xyz')
    save_xyz(mol_opt, xyz_path,
             comment=f'TDPP GS optimized  CAM-B3LYP/{args.basis}  E={mf_final.e_tot:.10f} Eh')

    grad_path = os.path.join(args.output_dir, f'gs_final_grad_{basis_tag}.npy')
    np.save(grad_path, de_final)
    print(f'[SAVED] {grad_path}')

    results = {
        'basis': args.basis,
        'ngpu': ngpu,
        'cuda_visible': os.environ.get('CUDA_VISIBLE_DEVICES', 'unset'),
        'e_initial': float(mf0.e_tot),
        'e_final': float(mf_final.e_tot),
        'grad_norm_initial': float(np.linalg.norm(de0)),
        'grad_norm_final': float(grad_norm_final),
        'max_grad_final': float(np.max(np.abs(de_final))),
        'initial_gradient': de0.tolist(),
        'final_gradient': de_final.tolist(),
        'optimized_coords_ang': (mol_opt.atom_coords() * BOHR2ANG).tolist(),
        'atom_symbols': [mol_opt.atom_symbol(i) for i in range(mol_opt.natm)],
        'timings': {
            'scf_initial': t_scf0,
            'grad_initial': t_grad0,
            'optimization': t_opt,
            'scf_final': t_scf_final,
            'grad_final': t_grad_final,
        },
    }
    save_json(results, os.path.join(args.output_dir,
                                    f'test1_gs_opt_{basis_tag}_{ngpu}gpu.json'))

    timing_summary([
        ('Initial SCF',           t_scf0),
        ('Initial gradient',      t_grad0),
        ('Geometry optimization', t_opt),
        ('Final SCF (verify)',    t_scf_final),
        ('Final gradient',        t_grad_final),
        ('TOTAL',                 t_scf0 + t_grad0 + t_opt + t_scf_final + t_grad_final),
    ])
    print(f'\n  Optimized geometry → {xyz_path}')
    print(f'  NOTE: Submit test2/3/4 only after this file exists.\n')

if __name__ == '__main__':
    main()
