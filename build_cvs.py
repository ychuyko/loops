#!/usr/bin/env python
"""
Script for building Collective Variables (CVs) using tICA analysis.

This script takes a PDB file, trajectory, atom range, and output directory as inputs,
performs tICA analysis, and generates:
- Visualization plots
- Main PLUMED file
- PLUMED file with top-contributing components
"""

import argparse
import os
import sys
from pathlib import Path
from typing import List,Tuple,Optional

import numpy as np
import pandas as pd
import itertools
import mdtraj as md
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from msmbuilder.featurizer import DihedralFeaturizer, AtomPairsFeaturizer
from msmbuilder.decomposition import tICA


# Constants
DEFAULT_HEIGHT: float = 10.0
DEFAULT_BIAS_FACTOR: int = 10
DEFAULT_PACE: int = 1000
DEFAULT_LAG_TIME: int = 5
DEFAULT_N_COMPONENTS: int = 1
DEFAULT_DIHEDRAL_TYPE: str = 'all'


def parse_atom_range(atom_range_str: str) -> dict:
    """Parse atom range string like '100-200', '1-100,200-300', or '100,150,200'.

    Args:
        atom_range_str: String in format 'start-end', multiple ranges '1-100,200-300', or comma-separated indices.

    Returns:
        List of atom indices (1-based).
    """
    chains = []
    result = []
    for part in atom_range_str.split(','):
        if '-' in part:
            start, end = part.split('-')
            chain = range(int(start), int(end) + 1)
            chains.append(chain)
            result.extend(chain)
        else:
            result.append(int(part.strip()))
        map_atom_indices = {i:k for i,k in enumerate(result)}        
    return map_atom_indices,chains


def create_torsion_label(atom_indices: List[int], label: str) -> str:
    """Create a PLUMED TORSION directive."""
    return f"TORSION ATOMS={atom_indices[0]},{atom_indices[1]},{atom_indices[2]},{atom_indices[3]} LABEL={label}\n"


def create_distance_label(atom_indices: List[int], label: str) -> str:
    """Create a PLUMED DISTANCE directive."""
    return f"DISTANCE ATOMS={atom_indices[0]},{atom_indices[1]} LABEL={label}\n"


def create_transformer_label(arg_name: str, func: str, offset: float) -> str:
    """Create a PLUMED MATHEVAL directive for sin/cos transformation."""
    return f"MATHEVAL ARG={arg_name} FUNC={func}(x)-{offset} LABEL={func}_{arg_name} PERIODIC=NO\n"


def create_mean_label(arg_name: str, offset: float, label: str) -> str:
    """Create a PLUMED MATHEVAL directive for distance transformation."""
    return f"MATHEVAL ARG={arg_name} FUNC={arg_name}-{offset} LABEL={label} PERIODIC=NO\n"


def build_tica(
    traj: List[md.Trajectory],
    atom_indices: Optional[any],
    lag_time: int,
    n_components: int,
    mode: str,
    dihed_types: Optional[List[str]] = None,
    atom_type: Optional[str] = None,
) -> Tuple[tICA, List[dict], List[np.ndarray], pd.DataFrame]:
    """Build and fit tICA model on dihedral features.

    Args:
        traj: List of trajectory objects.
        atom_indices: Range of atoms used for CVs (1-based).
        dihed_types: Dihedral types to featurize ('phi', 'psi', 'all').
        lag_time: Lag time for tICA.
        n_components: Number of tICA components.
        mode: CV type ('distance', 'dihedral')

    Returns:
        Tuple of (fitted tICA model, feature descriptions, transformed data, feature dataframe).
    """
    if mode == 'distance':
        topology_obj = traj[0].topology
        pair_list = []
        for e in atom_indices[1]:
            atom_indices0 = [k-1 for k in e]
            ca_index = topology_obj.select(f"name {atom_type} and index {' '.join([str(e) for e in atom_indices0])}")
            pair_list.extend([list(pair) for pair in itertools.combinations(ca_index, 2)])
        feat = AtomPairsFeaturizer(pair_indices=pair_list)
    else:
        if dihed_types == "all":
            types = ["phi", "psi"]
        else:
            types = dihed_types
        feat = DihedralFeaturizer(types=types)
    data_list = feat.fit_transform(traj)
    features = feat.describe_features(traj[0])
    feature_df = pd.DataFrame(features)

    tica_model = tICA(
        lag_time=lag_time,
        n_components=n_components,
        kinetic_mapping=False
    )
    tica_feat = tica_model.fit_transform([data_list[0]])

    return tica_model, features, tica_feat, feature_df


def generate_plots(
    workdir: str,
    tica_feat: List[np.ndarray],
    feature_df: pd.DataFrame,
    tica_model: tICA,
    mode: str,
) -> None:
    """Generate visualization plots for tICA analysis.

    Args:
        workdir: Output directory for plots.
        tica_feat: tICA transformed feature data.
        feature_df: DataFrame with feature descriptions.
        tica_model: Fitted tICA model.
        mode: CV type ('distance', 'dihedral')
    """
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), dpi=600)
    fig.tight_layout()

    # Plot 1: tICA projection over time
    axes[0].plot(tica_feat[0], c='blue')
    axes[0].set_ylabel("tIC Projection")
    axes[0].set_xlabel("Simulation time (ps)")

    # Plot 2: Feature loadings for first tIC component
    if mode == "dihedrals":
        labels = [
            f"resi-{e[0][0]}-{e[0][1]} {e[2]}({e[1]})"
            for e in zip(
                feature_df["resseqs"].to_list(),
                feature_df["featuregroup"].to_list(),
                feature_df["otherinfo"].to_list(),
            )
        ]
    else:
        labels = [f"resi-{e[0][0]}-{e[0][1]}" for e in zip(feature_df["resseqs"].to_list())]

    axes[1].bar(
        [i + 1 for i in range(len(tica_model.components_[0]))],
        tica_model.components_[0],
        color="green"
    )
    axes[1].set_xticklabels(labels, rotation=45, ha='right')
    axes[1].set_xticks([i + 1 for i in range(len(tica_model.components_[0]))])
    axes[1].set_xlabel("Feature")
    axes[1].set_ylabel("tIC loading")

    fig.savefig(f"{workdir}/tica_plot.png", bbox_inches="tight")
    plt.close(fig)


def generate_plumed_file(
    workdir: str,
    mode: str,
    top: md.Trajectory,
    tica_model: tICA,
    features: List[dict],
    atom_indices: Optional[any],
    output_name: str = "plumed.dat",
    height: float = DEFAULT_HEIGHT,
    bf: int = DEFAULT_BIAS_FACTOR,
    pace: int = DEFAULT_PACE,
) -> None:
    """Generate PLUMED input file for metadynamics simulation.

    Args:
        workdir: Output directory for PLUMED file.
        mode: 
        top: Topology trajectory object.
        tica_model: Fitted tICA model with components.
        features: List of feature descriptions from featurizer.
        atom_indices: Range of atoms used for CVs (1-based).
        output_name: Name of output PLUMED file.
        height: Initial hill height for metadynamics.
        bf: Bias factor for well-tempered metadynamics.
        pace: Metadynamics pace parameter.
    """
    tic_label = "tic_0"
    coeffs = ','.join(str(e) for e in tica_model.components_[0])
    tica_args = []
    processed_torsions = set()

    output_path = os.path.join(workdir, output_name)
    with open(output_path, "w") as f:
        f.write(f"WHOLEMOLECULES ENTITY0=1-{top.n_atoms}\n")
        for i, e in enumerate(features):
            if mode == "dihedral":
                # Convert to 1-based indexing for PLUMED
                inds = [atom_indices[0][k] for k in e['atominds']]
                label = f'{e["featuregroup"]}_{e["resseqs"][0]}_{e["resseqs"][1]}'
                arg_name = f"{e['otherinfo']}_{label}"
                tica_args.append(arg_name)
                if label in processed_torsions:
                    f.write(create_transformer_label(label, e['otherinfo'], offset=tica_model.means_[i]))
                elif label not in processed_torsions:
                    f.write(create_torsion_label(inds, label))
                    f.write(create_transformer_label(label, e['otherinfo'], offset=tica_model.means_[i]))
                    processed_torsions.add(label)

            else:
                inds = [k+1 for k in e["atominds"]]
                raw_label = f'resi_{e["resseqs"][0]}_{e["resseqs"][1]}'
                tica_args.append(raw_label)
                f.write(create_distance_label(inds,raw_label))
        f.write(f"COMBINE LABEL={tic_label} ARG={','.join(tica_args)} COEFFICIENTS={coeffs} PERIODIC=NO\n")
        f.write(
            f"METAD ARG={tic_label} SIGMA=0.1 HEIGHT={height} "
            f"FILE=HILLS CALC_RCT BIASFACTOR={bf} GRID_MIN=-5 GRID_MAX=5 GRID_BIN=100 PACE={pace} TEMP=300 LABEL=metad\n"
        )
        f.write("PRINT ARG=tic_0,metad.bias,metad.rbias STRIDE=5000 FILE=COLVAR\n")


def main():
    parser = argparse.ArgumentParser(
        description="Build Collective Variables using tICA analysis"
    )
    parser.add_argument(
        "--atoms", "-a",
        required=True,
        help="Atom range (e.g., '100-200' or '100,150,200')"
    )
    parser.add_argument(
        "--pdb", "-p",
        required=True,
        help="Path to PDB file (reference topology)"
    )
    parser.add_argument(
        "--traj", "-t",
        nargs="+",
        required=True,
        help="Path to trajectory file(s) (xtc) - multiple files supported"
    )
    parser.add_argument(
        "--output", "-o",
        required=True,
        help="Output directory for results"
    )
    parser.add_argument(
        "--cv-type",
        choices=['distance', 'dihedral'],
        default='distance',
        help="Type of collective variable (distance or dihedral)"
    )
    parser.add_argument(
        "--dihedral-type",
        choices=['all', 'phi', 'psi'],
        default=DEFAULT_DIHEDRAL_TYPE,
        help=f"Dihedral angle type for CVs (only used with --cv-type dihedral)"
    )
    parser.add_argument(
        "--n-components",
        type=int,
        default=DEFAULT_N_COMPONENTS,
        help=f"Number of tICA components (default: {DEFAULT_N_COMPONENTS})"
    )
    parser.add_argument(
        "--lag-time",
        type=int,
        default=DEFAULT_LAG_TIME,
        help=f"Lag time for tICA (default: {DEFAULT_LAG_TIME})"
    )
    parser.add_argument(
        "--atom-type",
        choices=['CA', 'CB', 'CM', 'all'],
        default='all',
        help="Atom type to use for pairs (CA, CB, CM (center of mass), or all atoms in range)"
    )
    parser.add_argument(
        "--n-features",
        type=int,
        default=0,
        help="Number of top features to include in plumed_components.dat (0 = all features)"
    )

    args = parser.parse_args()

    # Load topology
    print(f"Loading PDB: {args.pdb}")
    top = md.load(args.pdb)

    # Parse atom indices
    atom_indices = parse_atom_range(args.atoms)

    # Setup
    workdir = os.path.join(os.getcwd(), args.output)
    os.makedirs(workdir, exist_ok=True)

    try:
        if args.cv_type == 'distance':
            traj_list = [md.load(traj_file, top=top) for traj_file in args.traj]
        else: 
            traj_list = [md.load(traj_file, top=top, atom_indices=[e-1 for e in atom_indices[0].values()]) for traj_file in args.traj]

        tica_model, features, tica_feat, feature_df = build_tica(
            traj=traj_list,
            atom_indices=atom_indices,
            lag_time=args.lag_time,
            n_components=args.n_components,
            mode=args.cv_type,
            dihed_types=args.dihedral_type,
            atom_type=args.atom_type,
        )

        generate_plots(
            workdir=workdir,
            tica_feat=tica_feat,
            feature_df=feature_df,
            tica_model=tica_model,
            mode=args.cv_type
        )

        generate_plumed_file(
            workdir=workdir,
            mode=args.cv_type,
            top=top,
            tica_model=tica_model,
            features=features,
            atom_indices=atom_indices,
        )
        print(f"\nDone. Results saved to {workdir}")

    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
