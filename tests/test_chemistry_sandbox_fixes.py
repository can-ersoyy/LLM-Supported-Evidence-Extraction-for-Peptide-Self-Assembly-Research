"""Deterministic sandbox fixes: alias collisions, conjugate MW, H- prefix, pH, dedup keys."""

from __future__ import annotations

from peptide_extractor.agentic.chemistry_sandbox import (
    convert_concentration_to_mg_ml,
    estimate_peptide_mw,
    estimate_ph_from_solution,
    sanitize_and_validate_entries,
    split_sequence_and_caps,
)
from peptide_extractor.agentic.schemas import PeptideAlias
from peptide_extractor.db.peptide_entry import PeptideLLMEntry


def _entry(**kw) -> PeptideLLMEntry:
    base = dict(sequence="FF", type="hydrogel", solution="H2O", temperature=25.0, ph=7.0)
    base.update(kw)
    return PeptideLLMEntry(**base)


def test_alias_with_shared_sequence_does_not_copy_caps_of_another_derivative():
    aliases = [
        PeptideAlias(label="1a", sequence="FF", n_terminal="Acetylation", c_terminal="Amidation"),
        PeptideAlias(label="1b", sequence="FF", n_terminal="Fmoc", c_terminal="Free"),
    ]
    out, _ = sanitize_and_validate_entries(
        [_entry(sequence="FF", n_terminal=None, c_terminal=None)], aliases=aliases
    )
    assert out[0].n_terminal != "Fmoc"
    # A label still resolves to its own alias.
    out, _ = sanitize_and_validate_entries([_entry(sequence="1a")], aliases=aliases)
    assert out[0].sequence == "FF"
    assert out[0].n_terminal == "Acetylation"


def test_unique_alias_sequence_still_fills_caps():
    aliases = [PeptideAlias(label="P1", sequence="KLVFF", n_terminal="Acetylation")]
    out, _ = sanitize_and_validate_entries(
        [_entry(sequence="KLVFF", n_terminal=None)], aliases=aliases
    )
    assert out[0].n_terminal == "Acetylation"


def test_conjugate_partner_mass_counts_in_molar_conversion():
    plain = estimate_peptide_mw("FF", n_terminal="Free")
    nap = estimate_peptide_mw("FF", n_terminal="Free", conjugate_partner="Naphthalene")
    assert nap is not None and plain is not None
    assert abs(nap - plain - 168.1912) < 1e-3
    # A capped N-terminus already carries the group: no double counting.
    fmoc = estimate_peptide_mw("FF", n_terminal="Fmoc", conjugate_partner="Fmoc")
    assert fmoc == estimate_peptide_mw("FF", n_terminal="Fmoc")
    mg = convert_concentration_to_mg_ml(10, "mM", "FF", n_terminal="Free", conjugate_partner="Naphthalene")
    assert abs(mg - nap * 10 / 1000) < 1e-3


def test_hyphenated_one_letter_sequence_keeps_initial_histidine():
    seq, n_term, *_ = split_sequence_and_caps("H-F-F")
    assert seq == "HFF"
    assert n_term is None
    seq, n_term, *_ = split_sequence_and_caps("H-FF-OH")
    assert seq == "FF"
    assert n_term == "Free"


def test_sodium_phosphate_buffer_defaults_to_74():
    assert estimate_ph_from_solution("sodium phosphate buffer") == 7.4
    assert estimate_ph_from_solution("toluene") == 7.0  # golden convention for organic solvents


def test_stereoisomers_stay_separate_but_unspecified_chirality_merges():
    entries = [_entry(chirality="l"), _entry(chirality="d")]
    out, _ = sanitize_and_validate_entries(entries, estimate_solvent_ph=False)
    assert sorted(e.chirality for e in out) == ["d", "l"]

    # Unspecified chirality is not merged into the D form ...
    entries = [_entry(chirality=None), _entry(chirality="d", peptide_concentration=5.0)]
    out, _ = sanitize_and_validate_entries(entries, estimate_solvent_ph=False)
    assert len(out) == 2

    # ... and cyclic stays apart from linear.
    entries = [_entry(linear_cyclic="cyclic"), _entry(linear_cyclic="linear")]
    out, _ = sanitize_and_validate_entries(entries, estimate_solvent_ph=False)
    assert len(out) == 2

    entries = [_entry(chirality="l"), _entry(chirality=None)]
    out, _ = sanitize_and_validate_entries(entries, estimate_solvent_ph=False)
    assert len(out) == 1
    assert out[0].chirality == "l"


def test_degenerate_huge_number_is_dropped_not_crashing():
    # A looping model wrote a 3,845-digit incubation_period (PMID 16430299); float() overflowed.
    huge = int("6" + "0" * 3844)
    out, report = sanitize_and_validate_entries(
        [_entry(incubation_period=huge), _entry(sequence="KLVFF", incubation_period=1440)]
    )
    by_seq = {e.sequence: e for e in out}
    assert by_seq["FF"].incubation_period is None
    assert by_seq["KLVFF"].incubation_period == 1440
    assert any(i.field == "incubation_period" and i.auto_fixed for i in report.issues)


def test_implausible_incubation_period_is_dropped():
    out, _ = sanitize_and_validate_entries([_entry(incubation_period=1440000000000000)])
    assert out[0].incubation_period is None
