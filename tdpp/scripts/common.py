"""Shared TDPP geometry, helpers, and constants."""

import json
import os
import time
import numpy as np

HARTREE2EV   = 27.21138602
HARTREE2KCAL = 627.5094740631

TDPP_ATOM = '''
S      -4.395191      1.190296      0.000035
S       4.395197     -1.190290     -0.000001
O      -0.765113     -2.873183     -0.000014
O       0.765116      2.873174     -0.000044
N      -1.261992      1.703073      0.000020
N       1.261994     -1.703080      0.000043
C      -0.579215     -0.416556      0.000177
C      -1.710015      0.386238      0.000087
C       0.579215      0.416549      0.000174
C      -3.093775      0.010496      0.000018
C      -0.158900     -1.808826      0.000074
C       1.710016     -0.386246      0.000086
C       0.158901      1.808818      0.000048
C      -3.601188     -1.278336     -0.000098
C       3.093775     -0.010499      0.000007
C      -5.018692     -1.312206     -0.000144
C      -5.588284     -0.064179     -0.000114
C       3.601179      1.278338     -0.000038
C       5.018682      1.312216     -0.000139
C       5.588282      0.064192     -0.000092
H      -1.847673      2.526518      0.000018
H      -2.953114     -2.149757     -0.000155
H       1.847671     -2.526528      0.000090
H      -5.598431     -2.228515     -0.000218
H      -6.638507      0.194959     -0.000149
H       2.953095      2.149753     -0.000043
H       5.598417      2.228529     -0.000222
H       6.638507     -0.194938     -0.000122
'''

BOHR2ANG = 0.529177210903

def make_mol(basis, atom=None):
    import pyscf
    return pyscf.M(atom=atom or TDPP_ATOM, basis=basis, verbose=3)

def mol_from_xyz(xyz_path, basis):
    """Load geometry from XYZ file and build mol."""
    import pyscf
    coords = []
    with open(xyz_path) as f:
        lines = f.readlines()
    natm = int(lines[0])
    for line in lines[2:2+natm]:
        parts = line.split()
        sym = parts[0]
        x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
        coords.append(f'{sym}  {x:.10f}  {y:.10f}  {z:.10f}')
    atom_str = '\n'.join(coords)
    return pyscf.M(atom=atom_str, basis=basis, verbose=3)

def save_xyz(mol, path, comment=''):
    """Write mol geometry to XYZ file (coords in Angstrom)."""
    import pyscf
    syms  = [mol.atom_symbol(i) for i in range(mol.natm)]
    coords_ang = mol.atom_coords() * BOHR2ANG
    with open(path, 'w') as f:
        f.write(f'{mol.natm}\n')
        f.write(f'{comment}\n')
        for sym, (x, y, z) in zip(syms, coords_ang):
            f.write(f'{sym}  {x:.10f}  {y:.10f}  {z:.10f}\n')

def save_json(data, path):
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)
    print(f'[SAVED] {path}')

def header(title, basis, ngpu):
    sep = '=' * 65
    print(f'\n{sep}')
    print(f'  {title}')
    print(f'  Molecule : TDPP (28 atoms, 2S 2O 2N 12C 10H)')
    print(f'  Basis    : {basis}')
    print(f'  GPUs     : {ngpu}')
    print(f'  Started  : {time.strftime("%Y-%m-%d %H:%M:%S")}')
    print(sep)

def timing_summary(label_times):
    print(f'\n{"─" * 50}')
    print('  TIMING SUMMARY')
    print(f'{"─" * 50}')
    for label, t in label_times:
        print(f'  {label:<35} {t:>8.1f} s')
    print(f'{"─" * 50}')
