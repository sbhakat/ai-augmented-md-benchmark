"""Structural collective variable (CV) extraction from mmCIF/PDB ensembles using MDTraj."""

from __future__ import annotations

from pathlib import Path
import warnings

import mdtraj as md
import numpy as np


def load_ensemble(structure_path: str | Path) -> md.Trajectory:
    """Load a multi-model mmCIF or PDB structural ensemble cleanly with MDTraj."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Unlikely unit cell vectors detected",
            category=UserWarning,
        )
        return md.load(str(structure_path))


def extract_residue_chi1_chi2(
    traj: md.Trajectory,
    resid_0based: int,
    expected_resname: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute side-chain chi1 and chi2 dihedral angles (in radians) for a single residue.

    Parameters
    ----------
    traj : md.Trajectory
        Loaded multi-model ensemble.
    resid_0based : int
        Zero-based residue index in ``traj.topology``.
    expected_resname : str, optional
        If provided (e.g., ``"PHE"``), validates that the selected residue matches.
    """
    res = traj.topology.residue(resid_0based)
    if expected_resname is not None and res.name != expected_resname:
        raise ValueError(
            f"Residue at 0-based index {resid_0based} is {res.name}{res.resSeq}, "
            f"expected {expected_resname}."
        )

    c1_idx, c1_vals = md.compute_chi1(traj)
    c2_idx, c2_vals = md.compute_chi2(traj)

    p1 = [i for i, quad in enumerate(c1_idx) if traj.topology.atom(quad[0]).residue.index == resid_0based]
    p2 = [i for i, quad in enumerate(c2_idx) if traj.topology.atom(quad[0]).residue.index == resid_0based]
    if not p1 or not p2:
        raise ValueError(f"Could not locate both chi1 and chi2 for residue {res}.")

    return c1_vals[:, p1[0]].astype(np.float64), c2_vals[:, p2[0]].astype(np.float64)


def extract_atom_pair_distance(
    traj: md.Trajectory,
    resid1_0based: int,
    atom1_name: str,
    resid2_0based: int,
    atom2_name: str,
    expected_resname1: str | None = None,
    expected_resname2: str | None = None,
) -> np.ndarray:
    """Compute an inter-atomic Euclidean distance (in nm) across all frames of an ensemble."""
    r1 = traj.topology.residue(resid1_0based)
    r2 = traj.topology.residue(resid2_0based)
    if expected_resname1 is not None and r1.name != expected_resname1:
        raise ValueError(f"Residue {resid1_0based} is {r1.name}, expected {expected_resname1}.")
    if expected_resname2 is not None and r2.name != expected_resname2:
        raise ValueError(f"Residue {resid2_0based} is {r2.name}, expected {expected_resname2}.")

    sel1 = traj.topology.select(f"resid {resid1_0based} and name {atom1_name}")
    sel2 = traj.topology.select(f"resid {resid2_0based} and name {atom2_name}")
    if len(sel1) != 1 or len(sel2) != 1:
        raise ValueError(
            f"Expected unique atoms for ({resid1_0based}:{atom1_name}, {resid2_0based}:{atom2_name}), "
            f"got {sel1}, {sel2}."
        )

    return md.compute_distances(traj, [[int(sel1[0]), int(sel2[0])]])[:, 0].astype(np.float64)
