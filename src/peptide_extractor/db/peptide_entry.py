from pydantic import BaseModel
from peptide_extractor.utils import to_lowercase, to_uppercase, get_utc_now
from datetime import datetime
from enum import Enum
from typing import TYPE_CHECKING, Optional
from pydantic import ConfigDict
from sqlalchemy import Column, Text
from sqlmodel import DateTime, Field, Relationship, Session, SQLModel

if TYPE_CHECKING:
    from peptide_extractor.db.paper_metadata import PaperMetadata


class ExtractionMode(str, Enum):
    MANUAL = "manual"
    LLM = "llm"


class ExtractionMethod(str, Enum):
    DIRECT_PDF = "direct_pdf"
    FACTORED = "factored"
    MULTIMODAL_BLOCKS = "multimodal_blocks"
    TEXT = "text"
    AGENTIC = "agentic"


class PeptideAssemblyType(str, Enum):
    NONE = "none"
    RIBBON = "ribbon"
    NANOSPHERE = "nanosphere"
    ORGANOGEL = "organogel"
    TUBE = "tube"
    PARTICLE = "particle"
    VESICLE = "vesicle"
    HYDROGEL = "hydrogel"
    FIBER = "fiber"
    AMYLOID = "amyloid"


class PeptideConjugateMixture(str, Enum):
    PEPTIDE = "peptide"
    CONJUGATE = "conjugate"
    MIXTURE = "mixture"


class PeptideLinearity(str, Enum):
    LINEAR = "linear"
    CYCLIC = "cyclic"


class PeptideEntry(SQLModel, table=True):
    __tablename__: str = "peptide_entry"
    model_config = ConfigDict(populate_by_name=True)

    id: Optional[int] = Field(default=None, primary_key=True)
    paper_id: Optional[int] = Field(
        default=None, foreign_key="paper_metadata.id", index=True
    )

    sequence: str
    length: int
    type: Optional[str] = None

    n_terminal: Optional[str] = None
    c_terminal: Optional[str] = None

    temperature: Optional[float] = None
    ph: Optional[float] = None

    peptide_concentration: Optional[float] = None
    solution: Optional[str] = None
    solvent: Optional[str] = None
    volume_ratio: Optional[str] = None
    incubation_period: Optional[float] = None

    peptide_conjugate_mixture: Optional[str] = None
    conjugate_partner: Optional[str] = None
    linear_cyclic: Optional[str] = None
    chirality: Optional[str] = None

    detection_method: Optional[str] = None
    preparation_protocol: Optional[str] = None

    evidence_span: Optional[str] = Field(
        default=None,
        sa_column=Column(Text, nullable=True),
    )

    pmid: str = Field(index=True)
    database: Optional[str] = None
    extraction_mode: ExtractionMode = Field(
        default=ExtractionMode.MANUAL,
        sa_column_kwargs={"server_default": ExtractionMode.MANUAL.value},
        description="Extraction mode: 'manual' (golden dataset) or 'llm'",
    )
    extraction_method: Optional[ExtractionMethod] = Field(
        default=None,
        description="Extraction method used for LLM extraction ('direct_pdf', 'factored', 'multimodal_blocks', 'text', or 'agentic')",
    )
    model: Optional[str] = Field(
        default=None,
        description="String name for LLM used for extraction",
    )
    created_at: datetime = Field(
        sa_type=DateTime(timezone=True),  # type: ignore
        default_factory=get_utc_now,
    )
    updated_at: datetime = Field(
        sa_type=DateTime(timezone=True),  # type: ignore
        default_factory=get_utc_now,
        sa_column_kwargs={"onupdate": get_utc_now},
    )

    run_identifier: Optional[int] = Field(default=None, index=True)

    paper: Optional["PaperMetadata"] = Relationship()


# these are from peptide miner paper
solution_examples = [
    "acetic acid",
    "acetone",
    "acetonitrile",
    "acetyl acetone",
    "2-aminoethanol",
    "aniline",
    "anisole",
    "benzene",
    "benzonitrile",
    "benzyl alcohol",
    "1-butanol",
    "2-butanol",
    "i-butanol",
    "2-butanone",
    "t-butyl alcohol",
    "carbon disulfide",
    "carbon tetrachloride",
    "chlorobenzene",
    "chloroform",
    "cyclohexane",
    "cyclohexanol",
    "cyclohexanone",
    "di-n-butylphthalate",
    "1,1-dichloroethane",
    "1,2-dichloroethane",
    "diethylamine",
    "diethylene glycol",
    "diglyme",
    "dimethoxyethane",
    "glyme",
    "N,N-dimethylaniline",
    "dimethylformamide",
    "DMF",
    "dimethylphthalate",
    "dimethylsulfoxide",
    "DMSO",
    "dioxane",
    "ethanol",
    "ether",
    "ethyl acetate",
    "ethyl acetoacetate",
    "ethyl benzoate",
    "ethlyene glycol",
    "glycerin",
    "heptane",
    "1-heptanol",
    "hexane",
    "1-hexanol",
    "methanol",
    "methyl acetate",
    "methyl t-butyl ether",
    "MTBE",
    "methylene chloride",
    "1-octanol",
    "pentane",
    "1-pentanol",
    "2-pentanol",
    "3-pentanol",
    "2-pentanone",
    "3-pentanone",
    "1-propanol",
    "2-propanol",
    "pyridine",
    "tetrahydrofuran",
    "THF",
    "toluene",
    "water",
    "H2O",
    "D2O",
    "o-xylene",
    "p-xylene",
    "m-xylene",
    "heavy water",
    "water, heavy",
    "phosphate-buffered saline",
    "PBS",
    "sodium phosphate",
    "hexafluoro-2-propanol",
    "HFP",
    "HFIP",
    "phosphate buffer",
    "NaOH",
    "NaCl",
    "HCl",
    "glucono delta-lactone",
    "GdL",
    "dichloromethane",
    "1,3-butanediol",
    "dimethyl carbonate",
    "pyrimidine",
    "pyridine",
    "mesitylene",
    "octane",
    "decane",
    "isopropanol",
    "glycine",
]


class EvidenceSpan(BaseModel):
    sequence: Optional[str] = Field(
        default=None,
        # description="Exact verbatim quote from the text stating or showing the peptide sequence. Required if 'sequence' is extracted."
        description="Location [sec,p,s] of sequence",
    )
    type: Optional[str] = Field(
        default=None,
        # description="Exact verbatim quote identifying the assembly morphology (e.g., 'nanofibers', 'hydrogel'). Required if 'type' is extracted."
        description="Location [sec,p,s] of assembly morphology",
    )
    n_terminal: Optional[str] = Field(
        default=None,
        # description="Exact verbatim quote mentioning the N-terminal cap or modification (e.g., 'Fmoc-protected', 'Ac-')."
        description="Location [sec,p,s] of N-terminal modification",
    )
    c_terminal: Optional[str] = Field(
        default=None,
        # description="Exact verbatim quote mentioning the C-terminal cap or modification (e.g., 'amidated', '-NH2')."
        description="Location [sec,p,s] of C-terminal modification",
    )
    temperature: Optional[str] = Field(
        default=None,
        # description="Exact verbatim quote containing the temperature (e.g., 'incubated at 37 °C', 'room temperature'). Required if 'temperature' is extracted."
        description="Location [sec,p,s] of temperature",
    )
    ph: Optional[str] = Field(
        default=None,
        # description="Exact verbatim quote specifying the pH (e.g., 'adjusted to pH 7.4 with HCl'). Required if 'ph' is extracted."
        description="Location [sec,p,s] of pH",
    )
    peptide_concentration: Optional[str] = Field(
        default=None,
        # description="Exact verbatim quote specifying the peptide concentration (e.g., 'dissolved at 5 mg/mL', '10 wt%'). Required if 'peptide_concentration' is extracted."
        description="Location [sec,p,s] of peptide concentration",
    )
    solution: Optional[str] = Field(
        default=None,
        # description="Exact verbatim quote naming the primary solution or buffer (e.g., 'in 10 mM PBS buffer'). Required if 'solution' is extracted."
        description="Location [sec,p,s] of solution",
    )
    solvent: Optional[str] = Field(
        default=None,
        # description="Exact verbatim quote naming the organic co-solvent (e.g., 'pre-dissolved in HFIP')."
        description="Location [sec,p,s] of solvent",
    )
    incubation_period: Optional[str] = Field(
        default=None,
        # description="Exact verbatim quote stating the incubation duration (e.g., 'incubated for 24 h at RT'). Required if 'incubation_period' is extracted."
        description="Location [sec,p,s] of incubation period",
    )
    conjugate_partner: Optional[str] = Field(
        default=None,
        # description="Exact verbatim quote naming the conjugate partner or additive."
        description="Location [sec,p,s] of conjugate partner",
    )
    chirality: Optional[str] = Field(
        default=None,
        description="Location [sec,p,s] of peptide chirality",
    )

    def to_string(self):
        """Convert EvidenceSpan to a string that can be parsed as a python dict directly."""
        result = self.model_dump_json(exclude_none=True)
        return result


# this one is for LLM api (not db)
class PeptideLLMEntry(BaseModel):
    """Peptide Entry for a single peptide, there can be several entries in a single paper. Return null for fields that are not found."""

    # sequence: str = Field(description="Peptide sequence in letters. (e.g. 'FF')")
    sequence: str = Field(
        description="""
    The IUPAC amino acid sequence of the peptide using standard single-letter codes
    (e.g., 'ACDEFGHIKLMNPQRSTVWY'). Must contain only valid uppercase IUPAC single-letter
    residues. Do not include spaces, hyphens, numbers.
    """
    )

    type: Optional[PeptideAssemblyType] = Field(
        default=None,
        description="Peptide assembly type, one of the following: [none, ribbon, nanosphere, organogel, tube, particle, vesicle, hydrogel, fiber, amyloid].",
    )

    n_terminal: Optional[str] = Field(
        default=None, description="N termini of the peptide sequence"
    )
    c_terminal: Optional[str] = Field(
        default=None, description="C termini of the peptide sequence"
    )

    temperature: Optional[float] = Field(
        default=None,
        description="Reaction/assembly temperature in Celsius as a float (e.g. 25.0, 37.0). If reported as 'room temperature' or 'RT', convert to 25.0. Return null if not mentioned.",
    )
    ph: Optional[float] = Field(
        default=None, description="pH value (e.g. 7.4, 4.8 etc.)"
    )

    peptide_concentration: Optional[float] = Field(
        default=None,
        description="Peptide concentration numeric value (prefer mg/ml; if reported in mM, uM, M, or wt%, extract the numeric value here and set peptide_concentration_unit). Return null if not mentioned.",
    )
    peptide_concentration_unit: Optional[str] = Field(
        default=None,
        description="Unit for peptide_concentration as reported (e.g. 'mg/ml', 'wt%', 'mM', 'uM', 'M'). Leave null if already mg/ml or not mentioned.",
    )
    solution: Optional[str] = Field(
        default=None, description=f"Examples: {solution_examples}"
    )
    solvent: Optional[str] = None
    volume_ratio: Optional[list[int]] = Field(
        default=None,
        description="Examples: [50, 50] for 50% to 50% (v/v) or [30, 70] for 30% to 70% (v/v). The list should sum to 100 if there are multiple solvents. Return [1] if the solution is only made of a single solvent. Return null if not mentioned.",
    )
    incubation_period: Optional[int] = Field(
        default=None, description="Provided in minutes"
    )

    peptide_conjugate_mixture: Optional[PeptideConjugateMixture] = Field(
        default=None,
        description="Whether provided sequence is a single peptide, a conjugate or a mixture of multiple.",
    )
    conjugate_partner: Optional[str] = Field(
        default=None, description="Only provide in case it is not a single peptide"
    )
    linear_cyclic: Optional[PeptideLinearity] = Field(
        default=None, description="linear or cyclic"
    )
    chirality: Optional[str] = Field(
        default=None,
        description="Peptide chirality or stereochemical configuration, e.g., 'L' (all L-amino acids), 'D' (all D-amino acids), 'heterochiral' (mixed L- and D-residues), 'racemic' (equimolar mixture of enantiomers), or 'achiral'. Return null if not mentioned or cannot be inferred.",
    )
    detection_method: Optional[list[str]] = Field(
        default=None,
        description="Provide each identified method as a seperate item in the list as verbatim text from source text.",
    )
    preparation_protocol: Optional[str] = Field(
        default=None,
        description="Verbatim text from source text describing how the peptide was prepared or manufactured or synthesized.",
    )

    # evidence_span: Optional[EvidenceSpan] = Field(
    #    description="""Verbatim text sequences (1 per field - at least 5 words) from the source text grounding each extracted property.
    #    Different fields can have the same evidence if they are includes together (so duplicates are not an issue for evidence).
    #    Don't use "..." to truncate, just provide the shortest meaningful text sequence that represents (includes) that field.
    #    The sentences will be used for a text search to check for existence, so make sure you are actually just copying exactly what is in the text (including any formatting from the original text format like xml, md etc.)
    #    Example: \"The experiment was performed at room temperature (25 C)...\" -> EvidenceSpan for temperature: \"room temperature (25 C)\"""",
    # )

    evidence_span: Optional[EvidenceSpan] = Field(
        default=None,
        description="""
    Location annotations from the source text grounding each extracted property.
    Different fields can have the same location.
    Don't give anything else like any text evidence! Just provide the location where this information is found.
    Locations are marked with []: [sec-1/p-2/s-1], [sec-5/p-3/sec-1/p-1/s-11]...
    There can max be 1 location provided per field.
    Example: 
    [sec-2/p-1/sec-1/p-0/s-3] Assembly happened at 25 C. -> "temperature" : "[sec-2/p-1/sec-1/p-0/s-3]"
    """,
    )


# this one is for multiple entries
class PeptideExtractionResult(BaseModel):
    entries: list[PeptideLLMEntry]


def peptide_sequence_to_len(sequence: str) -> Optional[int]:
    return len(sequence) if sequence is not None else None


def peptide_conjugate_check(
    peptide_llm_entry: PeptideLLMEntry,
) -> Optional[PeptideConjugateMixture]:
    if peptide_llm_entry.peptide_conjugate_mixture == PeptideConjugateMixture.PEPTIDE:
        return None
    return peptide_llm_entry.conjugate_partner


def peptide_volume_ratio_to_str(ratio: Optional[list[int]]) -> Optional[str]:
    if ratio is None:
        return None
    if len(ratio) == 1:
        return str(ratio[0])
    if len(ratio) == 2:
        return f"{ratio[0]}/{ratio[1]}"
    if len(ratio) > 2:
        return ":".join([str(r) for r in ratio])
    return None


def peptide_llm_entry_to_peptide_entry(
    peptide_llm_entry: PeptideLLMEntry,
    paper_id: int,
    pmid: str,
    database: Optional[str] = None,
    model: Optional[str] = None,
    run_identifier: Optional[int] = None,
    extraction_method: Optional[ExtractionMethod] = None,
) -> PeptideEntry:
    return PeptideEntry(
        paper_id=paper_id,
        pmid=pmid,
        sequence=to_uppercase(peptide_llm_entry.sequence),
        length=peptide_sequence_to_len(peptide_llm_entry.sequence),
        type=to_lowercase(peptide_llm_entry.type),
        n_terminal=peptide_llm_entry.n_terminal,
        c_terminal=peptide_llm_entry.c_terminal,
        temperature=peptide_llm_entry.temperature,
        ph=peptide_llm_entry.ph,
        peptide_concentration=peptide_llm_entry.peptide_concentration,
        solution=peptide_llm_entry.solution,
        solvent=peptide_llm_entry.solvent,
        volume_ratio=peptide_volume_ratio_to_str(peptide_llm_entry.volume_ratio),
        incubation_period=peptide_llm_entry.incubation_period,
        peptide_conjugate_mixture=peptide_llm_entry.peptide_conjugate_mixture,
        conjugate_partner=peptide_conjugate_check(peptide_llm_entry),
        linear_cyclic=peptide_llm_entry.linear_cyclic,
        chirality=to_lowercase(peptide_llm_entry.chirality),
        detection_method=",".join(peptide_llm_entry.detection_method)
        if peptide_llm_entry.detection_method
        else None,
        preparation_protocol=peptide_llm_entry.preparation_protocol,
        evidence_span=peptide_llm_entry.evidence_span.to_string()
        if peptide_llm_entry.evidence_span is not None
        else None,
        extraction_mode=ExtractionMode.LLM,
        extraction_method=extraction_method,
        run_identifier=run_identifier,
        model=model,
        database=database,
    )


def split_peptide_entries_by_detection_method(
    run_identifier: int,
    save: bool = False,
    session: Optional[Session] = None,
) -> list[PeptideEntry]:
    """Return PeptideEntry records for a run split into one entry per detection method.

    Entries with multiple comma-separated detection methods are expanded into
    separate ``PeptideEntry`` instances (one per method) with identical fields.
    Entries with zero or one detection method are kept as a single entry.

    Args:
        run_identifier: The ``run_identifier`` to filter ``peptide_entry`` rows by.
        save: If True, persist the newly separated entries (for rows that had
            multiple detection methods) to the database. Defaults to False.
        session: Optional SQLModel Session. If omitted, uses ``get_session_context()``.

    Returns:
        List of separated ``PeptideEntry`` instances matching ``run_identifier``.
    """
    from peptide_extractor.db.database import get_records, get_session_context

    def _split(s: Session) -> list[PeptideEntry]:
        entries = get_records(PeptideEntry, session=s, run_identifier=run_identifier)
        separated_entries: list[PeptideEntry] = []
        new_entries_to_save: list[PeptideEntry] = []

        for entry in entries:
            methods = (
                [m.strip() for m in entry.detection_method.split(",") if m.strip()]
                if entry.detection_method
                else []
            )
            if len(methods) <= 1:
                if save:
                    separated_entries.append(entry)
                else:
                    base_data = entry.model_dump(
                        exclude={"id", "created_at", "updated_at", "extraction_mode"}
                    )
                    base_data["detection_method"] = methods[0] if methods else None
                    separated_entries.append(PeptideEntry(**base_data, extraction_mode=ExtractionMode.MANUAL))
                continue

            base_data = entry.model_dump(exclude={"id", "created_at", "updated_at", "extraction_mode"})
            for method in methods:
                base_data["detection_method"] = method
                new_entry = PeptideEntry(**base_data, extraction_mode=ExtractionMode.MANUAL)
                separated_entries.append(new_entry)
                if save:
                    s.add(new_entry)
                    new_entries_to_save.append(new_entry)

        if save and new_entries_to_save:
            s.commit()
            for new_entry in new_entries_to_save:
                s.refresh(new_entry)

        return separated_entries

    if session is not None:
        return _split(session)
    with get_session_context() as s:
        return _split(s)
