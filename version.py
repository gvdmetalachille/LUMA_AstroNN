"""
version.py

Advanced version management class inspired by semantic versioning.
Supports:
- major.minor.patch
- optional stage: dev / alpha / beta / candidate / final
- optional build number

Examples:
    Version((1, 2, 3))
    Version((1, 2, 3, "b", 4))
    Version("1.2.3-beta.4")
"""

STAGE_MAP = {
    "d": "dev",
    "a": "alpha",
    "b": "beta",
    "rc": "candidate",
    "f": "final",
}

STAGE_ORDER = {
    "dev": 0,
    "alpha": 1,
    "beta": 2,
    "candidate": 3,
    "final": 4,
}


class Version:
    """
    Version Class.

    Handles semantic-like versions with optional release stage and build number.

    Accepted forms:
        - (1, 2, 3)
        - (1, 2, 3, "b")
        - (1, 2, 3, "b", 4)
        - "1.2.3"
        - "1.2.3-beta"
        - "1.2.3-beta.4"
    """

    def __init__(self, version):
        self._major = 0
        self._minor = 0
        self._patch = 0
        self._type = "final"
        self._build = None
        self.version = version

    @property
    def version(self) -> str:
        """
        Return the full normalized version string.
        """
        suffix = ""

        if self._type is not None and self._type != "final":
            suffix = f"-{self._type}"

        if self._build is not None:
            suffix += f".{self._build}"

        return f"{self._major}.{self._minor}.{self._patch}{suffix}"

    @version.setter
    def version(self, value):
        """
        Parse and validate a version expressed as tuple/list/string.
        """
        parsed = self._parse_version_input(value)
        self._validate_and_assign(parsed)

    @property
    def major(self) -> int:
        return self._major

    @property
    def minor(self) -> int:
        return self._minor

    @property
    def patch(self) -> int:
        return self._patch

    @property
    def stage(self) -> str:
        return self._type

    @property
    def build(self):
        return self._build

    def _parse_version_input(self, value):
        """
        Normalize supported inputs into a 5-field tuple:
        (major, minor, patch, stage, build)
        """
        if isinstance(value, str):
            return self._parse_from_string(value)

        if isinstance(value, (tuple, list)):
            if len(value) < 3 or len(value) > 5:
                raise ValueError("Version tuple/list must have 3 to 5 fields.")
            return tuple(value)

        raise TypeError("Version must be a string, tuple, or list.")

    def _parse_from_string(self, value: str):
        """
        Parse versions like:
        - 1.2.3
        - 1.2.3-beta
        - 1.2.3-beta.4
        """
        if "-" in value:
            numeric_part, extra_part = value.split("-", 1)
        else:
            numeric_part, extra_part = value, None

        numeric_fields = numeric_part.split(".")
        if len(numeric_fields) != 3:
            raise ValueError("Version string must contain major.minor.patch")

        major, minor, patch = numeric_fields

        if extra_part is None:
            return major, minor, patch

        extra_fields = extra_part.split(".")
        if len(extra_fields) == 1:
            return major, minor, patch, extra_fields[0]
        if len(extra_fields) == 2:
            return major, minor, patch, extra_fields[0], extra_fields[1]

        raise ValueError("Invalid version suffix format.")

    def _validate_and_assign(self, version):
        """
        Validate the normalized fields and assign them to private attributes.
        Uses setattr to stay close to the reflective style shown in the course.
        """
        tags = ("_major", "_minor", "_patch")
        numeric_fields = version[:3]

        for tag, item in zip(tags, numeric_fields):
            if isinstance(item, str):
                if item.isdigit():
                    setattr(self, tag, int(item))
                else:
                    raise ValueError(f"{tag[1:].title()} version must be a number")
            elif isinstance(item, float):
                setattr(self, tag, int(item))
            elif isinstance(item, int):
                setattr(self, tag, item)
            else:
                raise TypeError(f"{tag[1:].title()} version has invalid type")

        if len(version) > 3:
            raw_type = version[3]

            if raw_type in STAGE_MAP:
                self._type = STAGE_MAP[raw_type]
            elif raw_type in STAGE_MAP.values():
                self._type = raw_type
            else:
                raise ValueError(f"Unknown version type '{raw_type}'")
        else:
            self._type = "final"

        if len(version) == 5:
            build = version[4]

            if isinstance(build, str):
                if build.isdigit():
                    self._build = int(build)
                else:
                    raise ValueError("Build must be an integer")
            elif isinstance(build, int):
                self._build = build
            else:
                raise TypeError("Build must be int or digit-string")
        else:
            self._build = None

    def as_tuple(self):
        """
        Return the internal version as a tuple.
        """
        return self._major, self._minor, self._patch, self._type, self._build

    def is_prerelease(self) -> bool:
        """
        Return True if the version is not final.
        """
        return self._type != "final"

    def bump_major(self):
        self._major += 1
        self._minor = 0
        self._patch = 0
        self._type = "final"
        self._build = None

    def bump_minor(self):
        self._minor += 1
        self._patch = 0
        self._type = "final"
        self._build = None

    def bump_patch(self):
        self._patch += 1
        self._type = "final"
        self._build = None

    def _cmp_tuple(self):
        """
        Comparison tuple used for ordering versions.
        """
        build_value = self._build if self._build is not None else -1
        return (
            self._major,
            self._minor,
            self._patch,
            STAGE_ORDER[self._type],
            build_value,
        )

    def __eq__(self, other):
        if not isinstance(other, Version):
            return NotImplemented
        return self._cmp_tuple() == other._cmp_tuple()

    def __lt__(self, other):
        if not isinstance(other, Version):
            return NotImplemented
        return self._cmp_tuple() < other._cmp_tuple()

    def __le__(self, other):
        if not isinstance(other, Version):
            return NotImplemented
        return self._cmp_tuple() <= other._cmp_tuple()

    def __gt__(self, other):
        if not isinstance(other, Version):
            return NotImplemented
        return self._cmp_tuple() > other._cmp_tuple()

    def __ge__(self, other):
        if not isinstance(other, Version):
            return NotImplemented
        return self._cmp_tuple() >= other._cmp_tuple()

    def __str__(self) -> str:
        """
        Human-readable form.
        """
        if self._type == "final":
            return f"Version {self._major}.{self._minor}.{self._patch}"
        return f"Version {self.version}"

    def __repr__(self):
        """
        Developer-friendly representation.
        """
        return f"Version('{self.version}')"