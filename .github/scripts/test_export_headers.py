"""Check Windows export stubs against the API declarations in the source tree."""

from __future__ import annotations

import re
import unittest
from pathlib import Path


class ExportHeadersTest(unittest.TestCase):
    def test_export_headers_by_component(self) -> None:
        src = Path(__file__).resolve().parents[2] / "src"
        cmake = (src / "CMakeLists.txt").read_text(encoding="utf-8")
        components = {
            "ZVEC_API": "zvec",
            "ZVEC_AILEGO_API": "zvec_ailego",
            "ZVEC_CORE_API": "zvec_core",
            "ZVEC_TURBO_API": "zvec_turbo",
        }
        expected = {component: set() for component in components.values()}
        for path in src.rglob("*"):
            if (
                path.suffix not in {".h", ".hh", ".hpp", ".hxx"}
                or path.name == "export.h"
            ):
                continue
            header = path.relative_to(src).as_posix().removeprefix("include/")
            for macro in re.findall(
                r"\bZVEC(?:_[A-Z]+)?_API\b", path.read_text(encoding="utf-8")
            ):
                expected[components[macro]].add(header)

        for component, headers in expected.items():
            match = re.search(
                rf"set\(ZVEC_EXPORT_HEADERS_{component}\s+([^)]+)\)", cmake
            )
            assert match, component
            assert set(match[1].split()) == headers, component
