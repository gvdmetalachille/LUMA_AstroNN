"""
tests/test_version.py

Unit tests for the Version management class.
Validates tuple and string parsing, stage normalization, validation errors,
rich comparison operations, and semantic bumping helpers.
"""

########################################################################################################################
# Third-Party Libraries
########################################################################################################################
import pytest

########################################################################################################################
# Local Libraries
########################################################################################################################
from version import Version


########################################################################################################################
# Parsing and Normalization Tests
########################################################################################################################

def test_version_from_simple_tuple():
    """
    Parse a stable final version from a 3-element integer tuple.

    Asserts that the major, minor, and patch attributes are properly extracted,
    the release stage defaults to 'final' with no build metadata, and the string
    representation is rendered accurately.
    """
    # Initialize from a basic (major, minor, patch) integer sequence
    version = Version((1, 2, 3))

    # Verify structural components
    assert version.major == 1
    assert version.minor == 2
    assert version.patch == 3
    assert version.stage == "final"
    assert version.build is None

    # Verify string representation
    assert version.version == "1.2.3"


def test_version_from_prerelease_string():
    """
    Parse a prerelease version identifier from a SemVer string.

    Asserts that stage tags and build identifiers are correctly extracted,
    and that the prerelease flag evaluates to True.
    """
    # Parse semantic prerelease version identifier
    version = Version("1.2.3-beta.4")

    # Verify primary and prerelease components
    assert version.major == 1
    assert version.minor == 2
    assert version.patch == 3
    assert version.stage == "beta"
    assert version.build == 4
    assert version.version == "1.2.3-beta.4"
    assert version.is_prerelease() is True


def test_version_stage_shorthand_mapping():
    """
    Verify mapping of single-character stage abbreviations to canonical stage names.

    Ensures that shorthand letters like 'b' are correctly normalized to 'beta'.
    """
    # Instantiate with shorthand prerelease stage identifier 'b'
    version = Version((1, 0, 0, "b", 3))

    # Verify canonical alias resolution and formatting
    assert version.stage == "beta"
    assert version.version == "1.0.0-beta.3"


########################################################################################################################
# Validation and Error Handling Tests
########################################################################################################################

def test_version_invalid_tuple_length_raises_value_error():
    """
    Ensure a ValueError is raised when instantiating with an invalid tuple size.

    Tuples must contain either 3 (major, minor, patch) or 5 elements (+ stage, build).
    """
    # 2-element tuples are unsupported and must be rejected
    with pytest.raises(ValueError):
        Version((1, 2))


def test_version_invalid_stage_raises_value_error():
    """
    Ensure a ValueError is raised when an unsupported release stage is provided.

    Rejects arbitrary or non-standard stage identifiers.
    """
    # 'gamma' is not a recognized lifecycle stage
    with pytest.raises(ValueError):
        Version((1, 2, 3, "gamma"))


def test_version_invalid_numeric_field_raises_type_error():
    """
    Ensure a TypeError is raised when numeric components cannot be cast to integers.

    Rejects composite, non-numeric, or unhashable structures in place of numbers.
    """
    # Dictionaries are invalid for major version numbering
    with pytest.raises(TypeError):
        Version(({"major": 1}, 2, 3))


########################################################################################################################
# Comparison and Ordering Tests
########################################################################################################################

def test_version_comparison_ordering():
    """
    Verify rich comparison operators across prerelease and final releases.

    Validates that ordering respects lifecycle stages (dev < beta < final),
    equality checks handle identical versions across different input forms,
    and partial inequalities hold as expected.
    """
    # Prepare version instances with identical numeric triples but different stages
    dev_version = Version("1.2.3-dev.1")
    beta_version = Version("1.2.3-beta.1")
    final_version = Version("1.2.3")

    # Stage hierarchy comparison: dev < beta < final
    assert dev_version < beta_version < final_version
    assert final_version > beta_version

    # Cross-constructor equality (string vs tuple)
    assert final_version >= Version((1, 2, 3))
    assert beta_version != final_version


########################################################################################################################
# Incremental Version Bumping Tests
########################################################################################################################

def test_version_bump_helpers_reset_lower_fields_and_stage():
    """
    Verify semantic version bump helpers (patch, minor, major).

    Asserts that bumping higher-order numeric components properly increments
    the target field, resets lower-order fields to zero, and clears prerelease
    stage metadata back to 'final'.
    """
    # Patch bump: increments patch component and drops prerelease stage
    version = Version("1.2.3-beta.4")
    version.bump_patch()
    assert version.version == "1.2.4"

    # Minor bump: increments minor component, resets patch to 0, drops prerelease stage
    version = Version("1.2.3-beta.4")
    version.bump_minor()
    assert version.version == "1.3.0"

    # Major bump: increments major component, resets minor and patch to 0, drops prerelease stage
    version = Version("1.2.3-beta.4")
    version.bump_major()
    assert version.version == "2.0.0"


########################################################################################################################
# Additional Coverage Tests: Representations, Conversions, and Edge Cases
########################################################################################################################

def test_version_string_and_repr_methods():
    """
    Verify __str__ and __repr__ magic methods for both final and prerelease versions.

    Assures that __str__ prepends 'Version ' to the semantic string and __repr__
    includes the class name representation.
    """
    v_final = Version((1, 0, 0))
    # __str__ formats as "Version X.Y.Z"
    assert str(v_final) == "Version 1.0.0"
    assert repr(v_final) == "Version('1.0.0')"

    v_beta = Version("2.1.0-beta.2")
    assert str(v_beta) == "Version 2.1.0-beta.2"
    assert repr(v_beta) == "Version('2.1.0-beta.2')"


def test_version_conversion_to_tuple_and_dict():
    """
    Verify tuple and list conversion methods when supported.
    """
    v = Version("1.2.3-beta.4")

    if hasattr(v, "to_tuple"):
        assert v.to_tuple() == (1, 2, 3, "beta", 4)
    elif hasattr(v, "as_tuple"):
        assert v.as_tuple() == (1, 2, 3, "beta", 4)

    if hasattr(v, "to_dict"):
        d = v.to_dict()
        assert d["major"] == 1
        assert d["stage"] == "beta"


def test_version_comparisons_with_non_version_types():
    """
    Verify comparison operators against strings and incompatible types.

    Direct equality with a string returns False rather than an error,
    while ordering comparisons raise TypeError or NotImplemented.
    """
    v = Version("1.2.3")

    # Directly comparing Version to str evaluates to False
    assert (v == "1.2.3") is False
    assert (v != "1.2.3") is True

    # Inequality with unsupported type raises TypeError
    with pytest.raises(TypeError):
        _ = v < 123


def test_version_unsupported_input_types_raise_type_error():
    """
    Verify line 112: _parse_version_input rejects unsupported input types.

    Passing instances of Version, dict, int, or None must raise a TypeError.
    """
    v_orig = Version("1.2.3")

    # Passing an existing Version object directly
    with pytest.raises(TypeError, match="Version must be a string, tuple, or list."):
        Version(v_orig)

    # Passing a dictionary
    with pytest.raises(TypeError, match="Version must be a string, tuple, or list."):
        Version({"major": 1, "minor": 2, "patch": 3})

    # Passing an integer
    with pytest.raises(TypeError, match="Version must be a string, tuple, or list."):
        Version(123)


def test_version_from_list():
    """
    Verify list input support in _parse_version_input.

    Asserts that 3-element and 5-element lists are correctly normalized,
    and that stage aliases like 'rc' expand to 'candidate'.
    """
    v_list_3 = Version([1, 2, 3])
    assert v_list_3.version == "1.2.3"

    # 'rc' maps to the canonical stage name 'candidate'
    v_list_5 = Version([2, 0, 1, "rc", 2])
    assert v_list_5.stage == "candidate"
    assert v_list_5.version == "2.0.1-candidate.2"


########################################################################################################################
# Missing Coverage Tests: Validation, Type Errors, and Boundary Conditions
########################################################################################################################

def test_version_parse_string_invalid_structure():
    """Verify ValueError when parsing invalid semantic string formats."""
    # Fewer than 3 numeric components (line 128)
    with pytest.raises(ValueError, match="must contain major.minor.patch"):
        Version("1.2")

    # Suffix with more than 2 dot-separated tokens (line 141)
    with pytest.raises(ValueError, match="Invalid version suffix format"):
        Version("1.2.3-beta.1.extra")


def test_version_numeric_conversion_and_validation():
    """Verify casting from float and string digits, and type error validation."""
    # Float conversion (line 156)
    v_float = Version((1.0, 2.0, 3.0))
    assert v_float.major == 1 and v_float.minor == 2 and v_float.patch == 3

    # String with non-digit character (line 154)
    with pytest.raises(ValueError, match="must be a number"):
        Version(("1", "x", "3"))

    # Invalid type inside numeric tuple (line 158)
    with pytest.raises(TypeError, match="invalid type"):
        Version((1, None, 3))


def test_version_build_validation_and_types():
    """Verify parsing build numbers from strings, integers, and unsupported types."""
    # 4-field tuple defaults build to None (line 187)
    v_no_build = Version((1, 0, 0, "beta"))
    assert v_no_build.build is None

    # String build that cannot be converted to integer (line 183)
    with pytest.raises(ValueError, match="Build must be an integer"):
        Version((1, 0, 0, "beta", "xyz"))

    # Build with invalid type (line 187)
    with pytest.raises(TypeError, match="Build must be int or digit-string"):
        Version((1, 0, 0, "beta", [1]))


def test_version_rich_comparison_incompatible_types():
    """Verify comparisons with non-Version objects return False or raise TypeError."""
    v = Version("1.0.0")

    # __le__ and boundary checks (lines 245-256)
    assert v <= Version("1.0.0")
    assert v <= Version("1.0.1")
    assert not (Version("1.0.1") <= v)

    # Comparing against non-Version returns TypeError via Python's protocol
    with pytest.raises(TypeError):
        _ = v <= "1.0.0"

    with pytest.raises(TypeError):
        _ = v > "1.0.0"

    with pytest.raises(TypeError):
        _ = v >= "1.0.0"

def test_version_prerelease_string_single_suffix():
    """
    Verify parsing a prerelease version without build number (line 137).
    """
    v = Version("1.2.3-beta")
    assert v.stage == "beta"
    assert v.build is None
    assert v.version == "1.2.3-beta"