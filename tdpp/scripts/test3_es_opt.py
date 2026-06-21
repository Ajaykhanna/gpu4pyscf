#!/usr/bin/env python
"""
Test 3 — Excited State Optimization (States 1–5)
=================================================
Method  : TDA / CAM-B3LYP / {basis}
Geometry: GS-optimized geometry from Test 1 (starting point for each state)
Task    : Optimize geometry on each excited-state PES (states 1–5, one by one)
          Excited state gradients are inherently computed at every optimization
          step.  The final geometry + final gradient are saved per state.

Notes:
  • geomeTRIC re-runs SCF + TDA at every step → full excited state gradient.
  • Each state is started fresh from the GS optimized geometry.
  • nstates is set to (target_state + 1) to avoid an off-by-one bounds check
    in gpu4pyscf's TDA gradient scanner convergence property.

Usage:
  python test3_es_opt.py --basis 6-31g* --xyz results/6-31gs/gs_opt_6-31gs.xyz \
                         --output-dir results/6-31gs/ --states 1 2 3 4 5
"""

import argparse
import os
import sys
import time

import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import (mol_from_xyz, save_xyz, save_json, header,
                    timing_summary, HARTREE2EV, BOHR2ANG)

def optimize_excited_state(xyz_path, basis, state, conv_tol, maxsteps, out_dir, basis_tag):
    """Run excited state geometry optimization for a single state."""
    from pyscf.geomopt import geometric_solver
    from gpu4pyscf.dft import rks

    print(f'\n{"─" * 55}')
    print(f'  Excited state optimization: S{state}')
    print(f'{"─" * 55}')

    mol = mol_from_xyz(xyz_path, basis)
    mf = rks.RKS(mol, xc='camb3lyp')
    mf.conv_tol = conv_tol

    # Initial SCF to seed the optimizer
    t0 = time.perf_counter()
    mf.kernel()
    t_scf0 = time.perf_counter() - t0
    print(f'  Initial SCF: E = {mf.e_tot:.10f} Eh ({t_scf0:.1f} s)')

    # Need nstates >= state + 1 (convergence check uses td.converged[state])
    nstates_needed = state + 1
    td = mf.TDA().set(nstates=nstates_needed)
    t0 = time.perf_counter()
    td.kernel()
    t_tda0 = time.perf_counter() - t0
    print(f'  Initial TDA S{state}: {td.e[state-1]*HARTREE2EV:.4f} eV ({t_tda0:.1f} s)')

    # Optimize on S{state} PES
    t0 = time.perf_counter()
    mol_es = geometric_solver.optimize(td, state=state, maxsteps=maxsteps)
    t_opt = time.perf_counter() - t0
    print(f'  Optimization complete ({t_opt:.1f} s)')

    # Final SCF + TDA + gradient on optimized geometry
    mf_final = rks.RKS(mol_es, xc='camb3lyp')
    mf_final.conv_tol = conv_tol
    t0 = time.perf_counter()
    mf_final.kernel()
    t_scf_f = time.perf_counter() - t0

    td_final = mf_final.TDA().set(nstates=nstates_needed)
    t0 = time.perf_counter()
    td_final.kernel()
    t_tda_f = time.perf_counter() - t0
    e_es_ev = float(td_final.e[state-1] * HARTREE2EV)
    print(f'  Final S{state}: E_gs={mf_final.e_tot:.8f} Eh  '
          f'E_exc={e_es_ev:.4f} eV')

    g_final = td_final.Gradients()
    g_final.state = state
    t0 = time.perf_counter()
    de_final = g_final.kernel()
    t_grad_f = time.perf_counter() - t0
    grad_norm = float(np.linalg.norm(de_final))
    print(f'  Final gradient norm: {grad_norm:.4e} Eh/Bohr ({t_grad_f:.1f} s)')

    # Save outputs
    xyz_out = os.path.join(out_dir, f'es_opt_S{state}_{basis_tag}.xyz')
    save_xyz(mol_es, xyz_out,
             comment=f'TDPP S{state} opt  CAM-B3LYP/{basis}  '
                     f'E_exc={e_es_ev:.4f}eV  |grad|={grad_norm:.2e}')
    grad_out = os.path.join(out_dir, f'es_opt_S{state}_{basis_tag}_grad.npy')
    np.save(grad_out, de_final)
    print(f'  Saved: {xyz_out}')

    return {
        'state': state,
        'e_gs_final': float(mf_final.e_tot),
        'e_exc_ev': e_es_ev,
        'grad_norm_final': grad_norm,
        'max_grad_final': float(np.max(np.abs(de_final))),
        'final_gradient': de_final.tolist(),
        'optimized_coords_ang': (mol_es.atom_coords() * BOHR2ANG).tolist(),
        'timings': {
            'scf_initial': t_scf0,
            'tda_initial': t_tda0,
            'optimization': t_opt,
            'scf_final': t_scf_f,
            'tda_final': t_tda_f,
            'grad_final': t_grad_f,
            'state_total': t_scf0 + t_tda0 + t_opt + t_scf_f + t_tda_f + t_grad_f,
        },
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--basis',      default='6-31g*')
    ap.add_argument('--xyz',        required=True,
                    help='GS-optimized XYZ from Test 1')
    ap.add_argument('--output-dir', default='results')
    ap.add_argument('--states',     type=int, nargs='+', default=[1,2,3,4,5])
    ap.add_argument('--maxsteps',   type=int, default=150)
    ap.add_argument('--conv-tol',   type=float, default=1e-10)
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    ngpu     = len(os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(','))
    basis_tag = args.basis.replace('*','s').replace('(','').replace(')','')

    header('Test 3: Excited State Geometry Optimization', args.basis, ngpu)
    print(f'  States     : {args.states}')
    print(f'  XYZ input  : {args.xyz}')
    print(f'  Max steps  : {args.maxsteps}')

    all_results = {}
    t_wall_start = time.perf_counter()

    for state in args.states:
        state_result = optimize_excited_state(
            xyz_path=args.xyz,
            basis=args.basis,
            state=state,
            conv_tol=args.conv_tol,
            maxsteps=args.maxsteps,
            out_dir=args.output_dir,
            basis_tag=basis_tag,
        )
        all_results[f'S{state}'] = state_result

    t_total = time.perf_counter() - t_wall_start

    results = {
        'basis': args.basis,
        'ngpu': ngpu,
        'cuda_visible': os.environ.get('CUDA_VISIBLE_DEVICES', 'unset'),
        'xyz_source': args.xyz,
        'states': args.states,
        'results': all_results,
        'total_wall_time_s': t_total,
    }
    save_json(results, os.path.join(args.output_dir,
                                    f'test3_es_opt_{basis_tag}_{ngpu}gpu.json'))

    print(f'\n{"=" * 55}')
    print('  EXCITED STATE OPTIMIZATION SUMMARY')
    print(f'{"=" * 55}')
    print(f'  {"State":<6} {"E_exc (eV)":>12} {"grad norm":>12} {"opt time (s)":>14}')
    print(f'  {"─"*6} {"─"*12} {"─"*12} {"─"*14}')
    for state in args.states:
        r = all_results[f'S{state}']
        print(f'  S{state:<5} {r["e_exc_ev"]:>12.4f} '
              f'{r["grad_norm_final"]:>12.4e} '
              f'{r["timings"]["state_total"]:>14.1f}')
    print(f'  {"─"*44}')
    print(f'  Total wall time: {t_total:.1f} s ({t_total/3600:.2f} h)')
    print(f'{"=" * 55}\n')

if __name__ == '__main__':
    main()
