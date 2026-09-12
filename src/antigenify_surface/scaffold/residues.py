"""The canonical amino-acid alphabet and its 1-letter <-> 3-letter maps."""

from __future__ import annotations

RESIDUE_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"

THREE_LETTER: dict[str, str] = {
    "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE",
    "G": "GLY", "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU",
    "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN", "R": "ARG",
    "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR",
}

ONE_LETTER: dict[str, str] = {three: one for one, three in THREE_LETTER.items()}


__all__ = ["ONE_LETTER", "RESIDUE_ALPHABET", "THREE_LETTER"]
