"""Shared helpers for building small Part 21 documents in tests."""

from __future__ import annotations

from pathlib import Path

import step21

#: NIST PMI test corpus (CTC/FTC/STC models; AP242 e1-e3 and AP203 files).
DATA_DIR = Path(__file__).parent / "data" / "NIST"

_HEADER = (
    "HEADER;FILE_DESCRIPTION((''),'2;1');"
    "FILE_NAME('x','t',(''),(''),'','','');FILE_SCHEMA(('{schema}'));ENDSEC;"
)


def step_text(data: str, *, schema: str = "AP242", before_data: str = "") -> str:
    """Wrap DATA-section records in a minimal, valid exchange structure.

    Args:
        data: The instance records, e.g. `"#1=POINT('p',(0.,0.,0.));"`.
        schema: The FILE_SCHEMA identifier.
        before_data: Text inserted between the HEADER and DATA sections
            (an ANCHOR or REFERENCE section).

    Returns:
        The complete Part 21 text.
    """
    return (
        "ISO-10303-21;"
        + _HEADER.format(schema=schema)
        + before_data
        + f"DATA;{data}ENDSEC;END-ISO-10303-21;"
    )


def model_of(data: str, *, schema: str = "AP242") -> step21.StepModel:
    """Parse `data` records (see `step_text`) into a model."""
    return step21.loads(step_text(data, schema=schema))


def one_instance(param_text: str) -> step21.EntityInstance:
    """Parse `#1=T(<param_text>);` and return instance #1."""
    return model_of(f"#1=T({param_text});")[1]


#: ISO 10303-11 8.4.1 Example 3: an extensible enumeration across five schemas.
EXAMPLE_3 = """
SCHEMA s1;
TYPE general_approval = EXTENSIBLE ENUMERATION OF (approved, rejected); END_TYPE;
END_SCHEMA;
SCHEMA s2; USE FROM s1 (general_approval);
TYPE domain2_approval = EXTENSIBLE ENUMERATION BASED_ON general_approval
  WITH (pending); END_TYPE;
END_SCHEMA;
SCHEMA s3; USE FROM s1 (general_approval);
TYPE domain3_approval = EXTENSIBLE ENUMERATION BASED_ON general_approval
  WITH (cancelled); END_TYPE;
END_SCHEMA;
SCHEMA s4; USE FROM s2 (domain2_approval); REFERENCE FROM s3 (domain3_approval);
TYPE specific_approval = ENUMERATION BASED_ON domain2_approval WITH (rework);
END_TYPE;
END_SCHEMA;
SCHEMA s5; USE FROM s1 (general_approval);
TYPE redundant_approval = ENUMERATION BASED_ON general_approval WITH (approved);
END_TYPE;
END_SCHEMA;
"""
