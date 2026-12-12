#!/usr/bin/env python3
"""Writes the C++ API reference pages from Doxygen's XML output.

Run from the repository root, after Doxygen:

    doxygen docs/Doxyfile
    python3 scripts/doxygen/cpp_reference.py docs/api/xml docs/reference/cpp

Each namespace and logical header group under `articulus` gets a page written in
the HTML structure that Zensical styles natively (`.doc`, `.doc-heading`,
`.doc-signature`, `.doc-labels`, `.doc-contents`, `.doc-children`), so the C++
API reference shares the site's theme, MathJax rendering, navigation, and search.
The output directory is replaced on every run.
"""

from __future__ import annotations

import html
import posixpath
import re
import shutil
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

# Implementation-detail namespaces, left out of the public reference
EXCLUDED_NAMESPACES = (
    "articulus::detail",
    "articulus::math::detail",
    "articulus::simd::detail",
    "articulus::cuda::detail",
)

# Anchor names for operators, whose symbols can't go in an anchor
OPERATOR_NAMES = {
    "=": "assign", "==": "eq", "!=": "ne", "<": "lt", ">": "gt", "<=": "le", ">=": "ge",
    "+": "add", "-": "sub", "*": "mul", "/": "div", "+=": "iadd", "-=": "isub",
    "*=": "imul", "/=": "idiv", "<<": "shl", ">>": "shr", "[]": "index", "()": "call",
    "->": "arrow", "!": "not", "bool": "bool",
}

# Titles of Doxygen's special sections, shown as admonitions
SECTION_TITLES = {
    "note": "Note", "warning": "Warning", "attention": "Attention", "remark": "Remark",
    "see": "See also", "return": "Returns", "pre": "Precondition", "post": "Postcondition",
    "since": "Since", "deprecated": "Deprecated", "todo": "Todo",
}

# Custom Articulus @par section titles rendered as admonitions (others render as bold subheadings)
PAR_ADMONITION_TYPES = {
    "Complexity": "note",
    "Hints": "tip",
    "Failure behaviour": "warning",
    "Reference": "info",
}

SIGNATURE_WIDTH = 90

# Algorithm header stems grouped by topic (shared across scalar, SIMD, and CUDA backends)
KINEMATICS_STEMS = {
    "kinematics", "frame_kinematics", "frame_kinematics_derivatives",
    "frame_kinematics_jvp", "frame_kinematics_vjp",
    "jacobian", "jacobian_time_derivative",
    "center_of_mass", "center_of_mass_jvp", "center_of_mass_vjp",
}

DYNAMICS_STEMS = {
    "rnea", "aba", "crba", "inverse_mass_matrix", "mass_matvec", "inverse_mass_matvec",
    "nonlinear_effects", "coriolis", "energy", "centroidal", "step",
}

DYNAMICS_DERIV_STEMS = {
    "rnea_derivatives", "rnea_jvp", "rnea_vjp",
    "aba_derivatives", "aba_jvp", "aba_vjp",
    "step_derivatives", "step_jvp", "step_vjp",
    "coriolis_jvp", "coriolis_vjp",
    "nonlinear_effects_jvp", "nonlinear_effects_vjp",
    "energy_jvp", "energy_vjp",
    "centroidal_derivatives", "centroidal_jvp", "centroidal_vjp",
    "mass_matvec_vjp",
    "parameter_derivatives", "parameter_regressor",
}

CONTACTS_STEMS = {
    "contacts", "contacts_jvp", "contacts_vjp",
    "constrained_dynamics", "constrained_dynamics_derivatives",
    "constrained_dynamics_jvp", "constrained_dynamics_vjp",
}

CONFIGURATION_STEMS = {
    "configuration", "configuration_derivatives", "configuration_jvp", "configuration_vjp",
}

WORKSPACE_STEMS = {
    "workspace", "derivative_workspace", "jvp_workspace", "vjp_workspace",
    "tangent_group", "joint_space_inertia", "mimic",
}

# Ordered page specifications: (page_path, page_title, display_name, intro)
PAGE_SPECS: list[tuple[str, str, str, str]] = [
    (
        "articulus/index",
        "articulus",
        "articulus",
        "Core types, kinematics, dynamics, contacts, and analytical derivatives for a single robot.",
    ),
    (
        "articulus/math",
        "articulus — Math",
        "articulus (math)",
        "Fixed-size vectors, 3x3 matrices, and numerical constants (`<articulus/math/*>`).",
    ),
    (
        "articulus/spatial",
        "articulus — Spatial algebra",
        "articulus (spatial)",
        "Spatial motions, forces, rigid-body inertias, 6x6 operators, transforms, and reference frames (`<articulus/spatial/*>`).",
    ),
    (
        "articulus/manifold",
        "articulus — Manifolds & Lie groups",
        "articulus (manifold)",
        "Unit quaternions and the `SO(2)`, `SO(3)`, `SE(2)`, and `SE(3)` Lie groups with analytical Jacobians (`<articulus/manifold/*>`).",
    ),
    (
        "articulus/model",
        "articulus — Model, joints & contacts",
        "articulus (model)",
        "Kinematic trees, joints, frames, contact sets, and host batch state (`<articulus/model/*>`, `<articulus/batch/batch.hpp>`).",
    ),
    (
        "articulus/workspaces",
        "articulus — Workspaces & model checks",
        "articulus (workspaces)",
        "Reusable algorithm scratch spaces and model inertia/mimic utilities (`<articulus/algorithm/*workspace.hpp>`).",
    ),
    (
        "articulus/kinematics",
        "articulus — Kinematics, Jacobians & COM",
        "articulus (kinematics)",
        "Forward kinematics, frame velocities and accelerations, Jacobians, center of mass, and their JVPs/VJPs.",
    ),
    (
        "articulus/dynamics",
        "articulus — Dynamics & centroidal",
        "articulus (dynamics)",
        "RNEA, ABA, CRBA, inverse mass matrix, mass-matrix products, Coriolis, nonlinear effects, energies, and centroidal momentum.",
    ),
    (
        "articulus/dynamics-derivatives",
        "articulus — Dynamics derivatives",
        "articulus (dynamics derivatives)",
        "Closed-form dense derivatives, JVPs, and VJPs of RNEA, ABA, Coriolis, nonlinear effects, energies, mass products, and centroidal dynamics.",
    ),
    (
        "articulus/contacts",
        "articulus — Contacts & constrained dynamics",
        "articulus (contacts)",
        "Contact Jacobians, contact accelerations, constrained forward dynamics, impulse dynamics, Delassus matrix, and their derivatives.",
    ),
    (
        "articulus/configuration",
        "articulus — Configuration operations",
        "articulus (configuration)",
        "Manifold `integrate`, `difference`, `interpolate`, `neutral`, `random_configuration`, validation, and their derivatives.",
    ),
    (
        "simd/index",
        "articulus::simd",
        "articulus::simd",
        "Packed-SIMD batches, thread pools, workspaces, and SIMD manifold primitives (`<articulus/simd.hpp>`).",
    ),
    (
        "simd/kinematics",
        "articulus::simd — Kinematics, Jacobians & COM",
        "articulus::simd (kinematics)",
        "Batched SIMD kinematics, frame velocities/accelerations, Jacobians, center of mass, and their JVPs/VJPs.",
    ),
    (
        "simd/dynamics",
        "articulus::simd — Dynamics & simulation steps",
        "articulus::simd (dynamics)",
        "Batched SIMD RNEA, ABA, CRBA, inverse mass matrix, nonlinear effects, Coriolis, energies, centroidal momentum, and semi-implicit Euler `step`.",
    ),
    (
        "simd/dynamics-derivatives",
        "articulus::simd — Dynamics derivatives",
        "articulus::simd (dynamics derivatives)",
        "Batched SIMD dense derivatives, JVPs, and VJPs of dynamics, centroidal momentum, and simulation steps.",
    ),
    (
        "simd/contacts",
        "articulus::simd — Contacts & constrained dynamics",
        "articulus::simd (contacts)",
        "Batched SIMD contact operations, constrained forward dynamics, impulse dynamics, and their derivatives.",
    ),
    (
        "simd/configuration",
        "articulus::simd — Configuration operations",
        "articulus::simd (configuration)",
        "Batched SIMD configuration `integrate`, `difference`, `interpolate`, and their derivatives.",
    ),
    (
        "cuda/index",
        "articulus::cuda",
        "articulus::cuda",
        "CUDA device models, batch buffers, launch configuration, zero-copy array binding, and device manifold operations (`<articulus/cuda.hpp>`).",
    ),
    (
        "cuda/kinematics",
        "articulus::cuda — Kinematics, Jacobians & COM",
        "articulus::cuda (kinematics)",
        "Batched CUDA kinematics, frame velocities/accelerations, Jacobians, center of mass, and their JVPs/VJPs.",
    ),
    (
        "cuda/dynamics",
        "articulus::cuda — Dynamics & simulation steps",
        "articulus::cuda (dynamics)",
        "Batched CUDA RNEA, ABA, CRBA, inverse mass matrix, nonlinear effects, Coriolis, energies, centroidal momentum, and semi-implicit Euler `step`.",
    ),
    (
        "cuda/dynamics-derivatives",
        "articulus::cuda — Dynamics derivatives",
        "articulus::cuda (dynamics derivatives)",
        "Batched CUDA dense derivatives, JVPs, and VJPs of dynamics, centroidal momentum, and simulation steps.",
    ),
    (
        "cuda/contacts",
        "articulus::cuda — Contacts & constrained dynamics",
        "articulus::cuda (contacts)",
        "Batched CUDA contact operations, constrained forward dynamics, impulse dynamics, and their derivatives.",
    ),
    (
        "cuda/configuration",
        "articulus::cuda — Configuration operations",
        "articulus::cuda (configuration)",
        "Batched CUDA configuration `integrate`, `difference`, `interpolate`, and their derivatives.",
    ),
    (
        "urdf",
        "articulus::urdf",
        "articulus::urdf",
        "URDF parser and loading options (`<articulus/io/urdf.hpp>`).",
    ),
    (
        "mjcf",
        "articulus::mjcf",
        "articulus::mjcf",
        "MuJoCo XML (MJCF) parser and loading options (`<articulus/io/mjcf.hpp>`).",
    ),
    (
        "viz",
        "articulus::viz",
        "articulus::viz",
        "Embedded browser viewer for single robots and multi-robot scenes (`<articulus/viz/viewer.hpp>`).",
    ),
]

SUBPAGES: dict[str, list[tuple[str, str]]] = {
    "articulus/index": [
        ("Math", "articulus/math"),
        ("Spatial algebra", "articulus/spatial"),
        ("Manifolds & Lie groups", "articulus/manifold"),
        ("Model, joints & contacts", "articulus/model"),
        ("Workspaces & checks", "articulus/workspaces"),
        ("Kinematics, Jacobians & COM", "articulus/kinematics"),
        ("Dynamics & centroidal", "articulus/dynamics"),
        ("Dynamics derivatives", "articulus/dynamics-derivatives"),
        ("Contacts & constrained dynamics", "articulus/contacts"),
        ("Configuration operations", "articulus/configuration"),
    ],
    "simd/index": [
        ("Kinematics, Jacobians & COM", "simd/kinematics"),
        ("Dynamics & simulation steps", "simd/dynamics"),
        ("Dynamics derivatives", "simd/dynamics-derivatives"),
        ("Contacts & constrained dynamics", "simd/contacts"),
        ("Configuration operations", "simd/configuration"),
    ],
    "cuda/index": [
        ("Kinematics, Jacobians & COM", "cuda/kinematics"),
        ("Dynamics & simulation steps", "cuda/dynamics"),
        ("Dynamics derivatives", "cuda/dynamics-derivatives"),
        ("Contacts & constrained dynamics", "cuda/contacts"),
        ("Configuration operations", "cuda/configuration"),
    ],
}


@dataclass
class Entry:
    """A namespace, class, or member, with its place on the site."""

    kind: str  # namespace, class, function, or attribute
    name: str
    full_name: str
    page: str
    anchor: str
    element: ET.Element | None
    labels: list[str] = field(default_factory=list)
    children: list[Entry] = field(default_factory=list)
    header: str = ""
    owner_ns: str = ""
    is_member: bool = False
    fallback_note: str = ""


def text_of(element: ET.Element | None) -> str:
    return "".join(element.itertext()) if element is not None else ""


def tidy(code: str) -> str:
    """C++ from Doxygen's spaced-out form: `std::vector< Vec3 >` -> `std::vector<Vec3>`."""
    code = re.sub(r"\s+", " ", code).strip()
    code = re.sub(r"<\s+", "<", code)
    code = re.sub(r"\s+>", ">", code)
    return re.sub(r"\s+,", ",", code)


def escape(text: str) -> str:
    """Plain text, safe from Markdown and HTML."""
    text = text.replace("\\", "\\\\")
    for char in "`*_[]":
        text = text.replace(char, "\\" + char)
    return text.replace("<", "&lt;")


def indent(text: str, prefix: str = "    ") -> str:
    return "\n".join(prefix + line if line else line for line in text.split("\n"))


def code_span(code: str) -> str:
    code = re.sub(r"\s+", " ", code).strip()
    return f"`` {code} ``" if "`" in code else f"`{code}`"


def anchor_name(name: str) -> str:
    if name.startswith("~"):
        return name[1:] + "-destructor"
    if name.startswith("operator") and not re.match(r"operator\w", name):
        symbol = name[len("operator") :].strip()
        return "operator-" + OPERATOR_NAMES.get(symbol, "".join(f"{ord(c):x}" for c in symbol))
    return re.sub(r"[^\w-]", "_", name)


def location_of(element: ET.Element) -> tuple[str, int]:
    location = element.find("location")
    if location is None:
        return ("", 0)
    return (location.get("file", ""), int(location.get("line", "0")))


def header_include_path(file_path: str) -> str:
    """Turn `include/articulus/algorithm/aba.hpp` into `articulus/algorithm/aba.hpp`."""
    if not file_path:
        return ""
    norm = file_path.replace("\\", "/")
    if norm.startswith("include/"):
        return norm[len("include/") :]
    if "/include/" in norm:
        return norm.split("/include/", 1)[1]
    return norm


def classify_algorithm_stem(stem: str) -> str:
    if stem in KINEMATICS_STEMS:
        return "kinematics"
    if stem in DYNAMICS_STEMS:
        return "dynamics"
    if stem in DYNAMICS_DERIV_STEMS:
        return "dynamics-derivatives"
    if stem in CONTACTS_STEMS:
        return "contacts"
    if stem in CONFIGURATION_STEMS:
        return "configuration"
    if stem in WORKSPACE_STEMS:
        return "workspaces"
    return "index"


def classify_page(namespace: str, file_path: str) -> str:
    """Assign a top-level symbol in `namespace` (from `file_path`) to its reference page."""
    inc = header_include_path(file_path)
    parts = inc.split("/")  # e.g. ["articulus", "algorithm", "simd", "aba.hpp"]
    stem = Path(inc).stem if inc else ""

    if namespace == "articulus::urdf":
        return "urdf"
    if namespace == "articulus::mjcf":
        return "mjcf"
    if namespace == "articulus::viz":
        return "viz"
    if len(parts) >= 2 and parts[1] == "simd":
        return "simd/index"
    if namespace == "articulus::math":
        return "articulus/math"

    if namespace == "articulus::simd":
        if len(parts) >= 4 and parts[1] == "algorithm" and parts[2] == "simd":
            sub = classify_algorithm_stem(stem)
            return f"simd/{sub}" if sub != "workspaces" else "simd/index"
        return "simd/index"

    if namespace == "articulus::cuda":
        if len(parts) >= 4 and parts[1] == "algorithm" and parts[2] == "cuda":
            sub = classify_algorithm_stem(stem)
            return f"cuda/{sub}" if sub != "workspaces" else "cuda/index"
        return "cuda/index"

    # Root namespace `articulus`
    if len(parts) >= 3:
        folder = parts[1]
        if folder == "math":
            return "articulus/math"
        if folder == "spatial":
            return "articulus/spatial"
        if folder == "manifold":
            return "articulus/manifold"
        if folder in ("model", "batch"):
            return "articulus/model"
        if folder == "algorithm":
            sub = classify_algorithm_stem(stem)
            return f"articulus/{sub}"
    return "articulus/index"


class Reference:
    def __init__(self, xml_dir: Path, docs_rel_root: str = "reference/cpp"):
        self.xml_dir = xml_dir
        self.docs_rel_root = docs_rel_root
        self.targets: dict[str, tuple[str, str]] = {}
        self.symbol_targets: dict[str, tuple[str, str]] = {}
        self.short_targets: dict[str, tuple[str, str]] = {}
        self.file_docs: dict[str, ET.Element] = {}
        self.current_page = ""
        self.current_ns = "articulus"

        index = ET.parse(xml_dir / "index.xml").getroot()
        ns_compounds = {
            compound.findtext("name"): compound.get("refid")
            for compound in index.findall("compound")
            if compound.get("kind") == "namespace" and self.documented(compound.findtext("name", ""))
        }

        # Load @file documentation blocks for public headers
        for compound in index.findall("compound"):
            if compound.get("kind") != "file":
                continue
            file_el = self.compound(compound.get("refid"))
            fpath, _ = location_of(file_el)
            inc = header_include_path(fpath)
            if not inc or "/detail/" in inc:
                continue
            detail = file_el.find("detaileddescription")
            if detail is not None and "".join(detail.itertext()).strip():
                self.file_docs[inc] = file_el

        # First pass: collect top-level members and classes per target page
        raw_ns_members: list[tuple[str, ET.Element, str, int]] = []
        raw_ns_classes: list[tuple[str, ET.Element]] = []
        cuda_algo_header: dict[str, tuple[str, str, int]] = {}

        for ns_name in sorted(ns_compounds):
            compound = self.compound(ns_compounds[ns_name])
            for section in compound.findall("sectiondef"):
                if section.get("kind") in ("friend", "define"):
                    continue
                for member in section.findall("memberdef"):
                    if member.get("prot") != "public":
                        continue
                    mname = member.findtext("name", "")
                    if not mname or mname.startswith("@"):
                        continue
                    if member.get("kind") not in ("function", "variable", "typedef", "enum"):
                        continue
                    # Drop explicit template instantiations (`extern template void foo<double>(...)`)
                    if member.get("kind") == "function" and "<" in mname and not mname.startswith("operator"):
                        continue
                    fpath, fline = location_of(member)
                    inc = header_include_path(fpath)
                    if ns_name == "articulus::cuda" and member.get("kind") == "function" and inc.startswith("articulus/algorithm/cuda/"):
                        page = classify_page(ns_name, fpath)
                        if mname not in cuda_algo_header:
                            cuda_algo_header[mname] = (page, inc, fline)
                    raw_ns_members.append((ns_name, member, fpath, fline))

            for inner in compound.findall("innerclass"):
                if inner.get("prot", "public") != "public":
                    continue
                cls_compound = self.compound(inner.get("refid"))
                raw_ns_classes.append((ns_name, cls_compound))

        # Route CUDA batch.hpp forward declarations (cudaStream_t overloads) onto their algorithm pages
        buckets: dict[str, tuple[list[tuple[str, ET.Element, str, int, str]], list[tuple[str, ET.Element]]]] = {
            page: ([], []) for page, *_ in PAGE_SPECS
        }
        for ns_name, member, fpath, fline in raw_ns_members:
            inc = header_include_path(fpath)
            mname = member.findtext("name", "")
            fallback_note = ""
            sort_header = inc
            sort_line = fline
            if (
                ns_name == "articulus::cuda"
                and member.get("kind") == "function"
                and inc == "articulus/batch/cuda/batch.hpp"
                and mname in cuda_algo_header
            ):
                page, sort_header, algo_line = cuda_algo_header[mname]
                sort_line = algo_line + 100000 + fline
                if not text_of(member.find("briefdescription")).strip():
                    fallback_note = "Overload accepting an explicit `cudaStream_t`."
            else:
                page = classify_page(ns_name, fpath)
            buckets[page][0].append((ns_name, member, sort_header, sort_line, fallback_note))

        for ns_name, cls_compound in raw_ns_classes:
            fpath, _ = location_of(cls_compound)
            page = classify_page(ns_name, fpath)
            buckets[page][1].append((ns_name, cls_compound))

        # Build Page Entry trees and populate self.targets across all pages first
        self.pages: list[tuple[str, str, str, Entry, list[str]]] = []
        for page, title, display_name, intro in PAGE_SPECS:
            raw_members, raw_classes = buckets[page]
            raw_members.sort(key=lambda item: (item[2], item[3]))
            raw_classes.sort(key=lambda item: location_of(item[1]))

            root_ns = {
                "articulus": "articulus",
                "simd": "articulus::simd",
                "cuda": "articulus::cuda",
                "urdf": "articulus::urdf",
                "mjcf": "articulus::mjcf",
                "viz": "articulus::viz",
            }[page.split("/")[0]]
            page_anchor = page.replace("/", ".")
            owner_entry = Entry("namespace", display_name, root_ns, page, page_anchor, None, owner_ns=root_ns)

            seen: dict[str, int] = {}

            def make_anchor(ns_prefix: str, name: str) -> str:
                base = f"{ns_prefix.replace('::', '.')}.{anchor_name(name)}"
                seen[base] = seen.get(base, 0) + 1
                return base if seen[base] == 1 else f"{base}-{seen[base]}"

            def qualify_name(ns_prefix: str, name: str) -> str:
                if ns_prefix == root_ns:
                    return name
                if ns_prefix.startswith(root_ns + "::"):
                    return f"{ns_prefix[len(root_ns) + 2 :]}::{name}"
                return f"{ns_prefix}::{name}"

            attributes = [
                self.member(
                    m,
                    ns,
                    page,
                    lambda n, p=ns: make_anchor(p, n),
                    show_header=True,
                    display_name=qualify_name(ns, m.findtext("name", "")),
                    header_override=hdr,
                    fallback_note=note,
                )
                for ns, m, hdr, _, note in raw_members
                if m.get("kind") != "function"
            ]
            classes = [self.cls(c, ns, page, root_ns=root_ns) for ns, c in raw_classes]
            functions = [
                self.member(
                    m,
                    ns,
                    page,
                    lambda n, p=ns: make_anchor(p, n),
                    show_header=True,
                    display_name=qualify_name(ns, m.findtext("name", "")),
                    header_override=hdr,
                    fallback_note=note,
                )
                for ns, m, hdr, _, note in raw_members
                if m.get("kind") == "function"
            ]
            owner_entry.children = attributes + classes + functions

            # Collect distinct headers on this page that have @file documentation, in order
            page_headers: list[str] = []
            for child in owner_entry.children:
                if child.header and child.header in self.file_docs and child.header not in page_headers:
                    page_headers.append(child.header)

            self.pages.append((page, title, intro, owner_entry, page_headers))

    @staticmethod
    def documented(namespace: str) -> bool:
        if namespace != "articulus" and not namespace.startswith("articulus::"):
            return False
        return not any(
            namespace == excluded or namespace.startswith(excluded + "::")
            for excluded in EXCLUDED_NAMESPACES
        )

    def compound(self, refid: str) -> ET.Element:
        return ET.parse(self.xml_dir / f"{refid}.xml").getroot().find("compounddef")

    def class_contents(self, compound: ET.Element, owner: Entry) -> list[Entry]:
        """Public members and nested classes of a class/struct."""
        members = []
        for section in compound.findall("sectiondef"):
            if section.get("kind") in ("friend", "define"):
                continue
            for member in section.findall("memberdef"):
                if member.get("prot") == "public" and not member.findtext("name", "").startswith("@"):
                    if member.get("kind") in ("function", "variable", "typedef", "enum"):
                        members.append(member)
        members.sort(key=location_of)

        classes = [
            self.compound(inner.get("refid"))
            for inner in compound.findall("innerclass")
            if inner.get("prot", "public") == "public"
        ]
        classes.sort(key=location_of)

        seen: dict[str, int] = {}

        def anchor(name: str) -> str:
            base = f"{owner.anchor}.{anchor_name(name)}"
            seen[base] = seen.get(base, 0) + 1
            return base if seen[base] == 1 else f"{base}-{seen[base]}"

        attributes = [
            self.member(m, owner.full_name, owner.page, anchor, is_member=True)
            for m in members
            if m.get("kind") != "function"
        ]
        nested = [self.cls(c, owner.full_name, owner.page) for c in classes]
        functions = [
            self.member(m, owner.full_name, owner.page, anchor, is_member=True)
            for m in members
            if m.get("kind") == "function"
        ]
        return attributes + nested + functions

    def register_symbol(self, full_name: str, short_name: str, page: str, anchor: str) -> None:
        self.symbol_targets.setdefault(full_name, (page, anchor))
        # Prefer root `articulus::` namespace for unqualified short-name lookups
        if short_name not in self.short_targets or full_name == f"articulus::{short_name}":
            self.short_targets[short_name] = (page, anchor)

    def cls(self, compound: ET.Element, owner_ns: str, page: str, root_ns: str = "") -> Entry:
        full = compound.findtext("compoundname")
        prefix = root_ns or owner_ns
        name = full[len(prefix) + 2 :] if full.startswith(prefix + "::") else (
            full[len(owner_ns) + 2 :] if full.startswith(owner_ns + "::") else full
        )
        anchor = re.sub(r"[^\w.-]", "_", full.replace("::", "."))
        fpath, _ = location_of(compound)
        entry = Entry(
            "class",
            name,
            full,
            page,
            anchor,
            compound,
            header=header_include_path(fpath),
            owner_ns=owner_ns,
        )
        self.targets[compound.get("id")] = (entry.page, entry.anchor)
        self.register_symbol(full, full.split("::")[-1], entry.page, entry.anchor)
        entry.children = self.class_contents(compound, entry)
        return entry

    def member(
        self,
        member: ET.Element,
        owner_ns: str,
        page: str,
        anchor_fn,
        show_header: bool = False,
        display_name: str | None = None,
        header_override: str = "",
        is_member: bool = False,
        fallback_note: str = "",
    ) -> Entry:
        kind = member.get("kind")
        raw_name = member.findtext("name")
        name = display_name or raw_name
        fpath, _ = location_of(member)
        hdr = header_override or header_include_path(fpath)
        entry = Entry(
            "function" if kind == "function" else "attribute",
            name,
            f"{owner_ns}::{raw_name}",
            page,
            anchor_fn(raw_name),
            member,
            header=hdr if show_header else "",
            owner_ns=owner_ns,
            is_member=is_member,
            fallback_note=fallback_note,
        )
        if member.get("static") == "yes":
            entry.labels.append("static")
        if member.get("virt") == "virtual":
            entry.labels.append("virtual")
        if member.get("virt") == "pure-virtual":
            entry.labels.append("pure-virtual")
        if kind == "variable" and member.get("constexpr") == "yes":
            entry.labels.append("constexpr")
        if kind in ("typedef", "enum"):
            entry.labels.append(kind)
        self.targets[member.get("id")] = (entry.page, entry.anchor)
        self.register_symbol(entry.full_name, raw_name, entry.page, entry.anchor)
        return entry

    # Pages

    def write(self, out_dir: Path) -> None:
        if out_dir.exists():
            shutil.rmtree(out_dir)
        intro_by_page = {page: intro for page, _, _, intro in PAGE_SPECS}
        for page, title, intro, entry, page_headers in self.pages:
            self.current_page = page
            self.current_ns = entry.owner_ns
            parts = [f"# {escape(title)}", intro]
            if page in SUBPAGES:
                rows = ["| Section | Contents |", "| --- | --- |"]
                for label, target in SUBPAGES[page]:
                    rows.append(f"| [{label}]({self.href(target)}) | {intro_by_page.get(target, '')} |")
                parts.append("\n".join(rows))
            if page_headers:
                parts.append(self.render_file_notes(page_headers))
            if entry.children:
                parts.append(self.render(entry, 2))
            text = "\n\n".join(parts)
            path = out_dir / f"{page}.md"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(re.sub(r"\n{3,}", "\n\n", text).rstrip() + "\n", encoding="utf-8")

    def render_file_notes(self, headers: list[str]) -> str:
        blocks: list[str] = []
        for hdr in headers:
            file_el = self.file_docs[hdr]
            desc_blocks = Description(self).blocks(file_el.find("briefdescription"))
            desc_blocks += Description(self).blocks(file_el.find("detaileddescription"))
            body = "\n\n".join(desc_blocks).strip()
            if body:
                blocks.append(f'??? info "Header notes — `{hdr}`"\n\n' + indent(body))
        return "\n\n".join(blocks)

    def resolve_symbol(self, token: str) -> tuple[str, str] | None:
        cleaned = token.strip()
        if cleaned.startswith("::"):
            cleaned = cleaned[2:]
        if cleaned in self.symbol_targets:
            return self.symbol_targets[cleaned]
        if "::" not in cleaned:
            for prefix in (self.current_ns, "articulus"):
                candidate = f"{prefix}::{cleaned}"
                if candidate in self.symbol_targets:
                    return self.symbol_targets[candidate]
            return self.short_targets.get(cleaned)
        if not cleaned.startswith("articulus::"):
            candidate = f"articulus::{cleaned}"
            if candidate in self.symbol_targets:
                return self.symbol_targets[candidate]
        return None

    def href(self, page: str, anchor: str = "") -> str:
        """Link to another reference page, relative to the page being written."""
        path = posixpath.relpath(f"{page}.md", posixpath.dirname(self.current_page) or ".")
        return f"{path}#{anchor}" if anchor else path

    def docs_root_href(self, filename: str) -> str:
        """Link to a file at the docs/ root (such as articulus_math.pdf) from self.current_page."""
        current_full = f"{self.docs_rel_root}/{self.current_page}.md"
        return posixpath.relpath(filename, posixpath.dirname(current_full))

    def link(self, refid: str | None, label: str) -> str:
        if refid not in self.targets:
            return label
        return f"[{label}]({self.href(*self.targets[refid])})"

    def render(self, entry: Entry, level: int) -> str:
        css = "module" if entry.kind == "namespace" else entry.kind
        name = entry.name
        labels = "".join(
            f'<small class="doc doc-label doc-label-{label}"><code>{label}</code></small>'
            for label in entry.labels
        )
        labels = f' <span class="doc doc-labels">{labels}</span>' if labels else ""
        out = [
            f'<div class="doc doc-object doc-{css}" markdown>',
            f'{"#" * level} <span class="doc doc-object-name doc-{css}-name">{html.escape(name, quote=False)}</span>'
            f"{labels} {{ #{entry.anchor} .doc .doc-heading }}",
        ]
        signature = self.signature(entry)
        if signature:
            out.append(f"```cpp {{ .doc-signature }}\n{signature}\n```")
        first = " first" if entry.kind == "namespace" else ""
        out.append(f'<div class="doc doc-contents{first}" markdown>')
        out += self.description(entry)
        if entry.children:
            out.append('<div class="doc doc-children" markdown>')
            out += [self.render(child, min(level + 1, 6)) for child in entry.children]
            out.append("</div>")
        out += ["</div>", "</div>"]
        return "\n\n".join(out) + "\n"

    def description(self, entry: Entry) -> list[str]:
        element = entry.element
        if element is None:
            return []
        out = []
        if entry.kind == "class":
            bases = [
                self.link(base.get("refid"), code_span(tidy(text_of(base))))
                for base in element.findall("basecompoundref")
                if base.get("prot") == "public"
            ]
            if bases:
                out.append(f'<p class="doc doc-class-bases" markdown="span">Bases: {", ".join(bases)}</p>')
            include = element.find("includes")
            if include is not None:
                header = header_include_path(text_of(include).strip())
                out.append(code_span(f"#include <{header}>"))
            elif entry.header:
                out.append(code_span(f"#include <{entry.header}>"))
        elif entry.header:
            out.append(code_span(f"#include <{entry.header}>"))

        prev_ns = self.current_ns
        if entry.owner_ns:
            self.current_ns = entry.owner_ns
        desc = Description(self, is_member=entry.is_member)
        body_blocks = desc.blocks(element.find("briefdescription"))
        body_blocks += desc.blocks(element.find("detaileddescription"))
        # For namespace-scope @overload functions, avoid Doxygen's misleading "member function" boilerplate
        if not entry.is_member and body_blocks:
            canned = (
                "This is an overloaded member function, provided for convenience. "
                "It differs from the above function only in what argument(s) it accepts."
            )
            if body_blocks[0] == canned:
                if len(body_blocks) > 1:
                    body_blocks = body_blocks[1:]
                else:
                    body_blocks[0] = (
                        "This is an overloaded function, provided for convenience. "
                        "It differs from the above function only in what argument(s) it accepts."
                    )
        if not body_blocks and entry.fallback_note:
            body_blocks = [entry.fallback_note]
        out += body_blocks
        self.current_ns = prev_ns
        if element.get("kind") == "enum":
            rows = ["| Value | Description |", "| --- | --- |"]
            for value in element.findall("enumvalue"):
                label = value.findtext("name") + (
                    " " + tidy(text_of(value.find("initializer"))) if value.find("initializer") is not None else ""
                )
                details = Description(self).blocks(value.find("briefdescription"))
                details += Description(self).blocks(value.find("detaileddescription"))
                rows.append(f"| {code_span(label)} | {' '.join(details).replace('|', chr(92) + '|')} |")
            out.append("\n".join(rows))
        return out

    # Signatures

    def signature(self, entry: Entry) -> str:
        element = entry.element
        if element is None:
            return ""
        kind = element.get("kind")
        template = self.template(element)
        if kind in ("class", "struct", "union"):
            return f"{template}\n{kind} {entry.name}" if template else f"{kind} {entry.name}"
        if kind == "function":
            line = self.function(element, entry.name)
        elif kind == "variable":
            line = self.variable(element, entry.name)
        elif kind == "typedef":
            target = tidy(text_of(element.find("type")))
            if (element.findtext("definition") or "").startswith("using"):
                line = f"using {entry.name} = {re.sub(r'^typedef ', '', target)}"
            else:
                line = f"typedef {target} {entry.name}{tidy(element.findtext('argsstring') or '')}"
        elif kind == "enum":
            underlying = tidy(text_of(element.find("type")))
            line = f"enum {'class ' if element.get('strong') == 'yes' else ''}{entry.name}"
            line += f" : {underlying}" if underlying else ""
        else:
            return ""
        return f"{template}\n{line}" if template else line

    @staticmethod
    def template(element: ET.Element) -> str:
        params = element.find("templateparamlist")
        if params is None:
            return ""
        parts = []
        for param in params.findall("param"):
            text = tidy(text_of(param.find("type")))
            name = param.findtext("declname") or param.findtext("defname")
            if name and not text.endswith(name):
                text += f" {name}"
            if param.find("defval") is not None:
                text += f" = {tidy(text_of(param.find('defval')))}"
            parts.append(text)
        return f"template<{', '.join(parts)}>"

    @staticmethod
    def parameter(param: ET.Element) -> str:
        text = tidy(text_of(param.find("type")))
        name = param.findtext("declname")
        if name:
            text += ("" if text.endswith(("&", "*")) or not text else " ") + name
        text += tidy(param.findtext("array") or "")
        if param.find("defval") is not None:
            text += f" = {tidy(text_of(param.find('defval')))}"
        return text

    def function(self, element: ET.Element, name: str) -> str:
        qualifiers = []
        if element.get("explicit") == "yes":
            qualifiers.append("explicit")
        if element.get("static") == "yes":
            qualifiers.append("static")
        if element.get("virt") in ("virtual", "pure-virtual"):
            qualifiers.append("virtual")
        if element.get("constexpr") == "yes":
            qualifiers.append("constexpr")
        returns = tidy(text_of(element.find("type")))
        while True:
            stripped = re.sub(
                r"^(inline|static|virtual|explicit|constexpr|ARTICULUS_HD|ARTICULUS_FORCEINLINE)(?:\s+|$)",
                "",
                returns,
            )
            if stripped == returns:
                break
            returns = stripped
        head = " ".join(qualifiers + ([returns] if returns else []) + [name])
        params = [self.parameter(param) for param in element.findall("param")]
        args = element.findtext("argsstring") or ""
        suffix = tidy(args[args.rfind(")") + 1 :]) if ")" in args else ""
        suffix = re.sub(r"\s*=\s*", " = ", suffix).strip()
        suffix = f" {suffix}" if suffix else ""
        line = f"{head}({', '.join(params)}){suffix}"
        if len(line) <= SIGNATURE_WIDTH or not params:
            return line
        return f"{head}(\n" + ",\n".join(f"    {param}" for param in params) + f"\n){suffix}"

    @staticmethod
    def variable(element: ET.Element, name: str) -> str:
        qualifiers = []
        if element.get("static") == "yes":
            qualifiers.append("static")
        if element.get("constexpr") == "yes":
            qualifiers.append("constexpr")
        vtype = re.sub(r"^(static|constexpr)\s+", "", tidy(text_of(element.find("type"))))
        line = " ".join(qualifiers + [vtype, name]) + tidy(element.findtext("argsstring") or "")
        initializer = tidy(text_of(element.find("initializer")))
        if initializer and len(line) + len(initializer) + 1 <= SIGNATURE_WIDTH:
            line += initializer if initializer.startswith("{") else f" {initializer}"
        return line


class Description:
    """Markdown blocks from a Doxygen description."""

    def __init__(self, reference: Reference, is_member: bool = False):
        self.reference = reference
        self.is_member = is_member

    def blocks(self, element: ET.Element | None) -> list[str]:
        out = []
        if element is None:
            return out
        for child in element:
            if child.tag == "para":
                out += self.para(child)
            elif child.tag in ("sect1", "sect2", "sect3", "sect4"):
                title = re.sub(r"\s+", " ", text_of(child.find("title"))).strip()
                if title:
                    out.append(f"**{escape(title)}**")
                out += self.blocks(child)
        return out

    def para(self, para: ET.Element) -> list[str]:
        blocks: list[str] = []
        inline: list[str] = []

        def flush():
            text = re.sub(r"\s+", " ", "".join(inline)).strip()
            text = re.sub(r"([(\[])\s+(\$)", r"\1\2", text)
            text = re.sub(r"(\w-)\s+(\$)", r"\1\2", text)
            if re.match(r"([#>+-]|\d+\.)\s", text):
                text = "\\" + text
            if text:
                blocks.append(text)
            inline.clear()

        if para.text:
            inline.append(escape(para.text))
        for child in para:
            block = self.block(child)
            if block is None:
                inline.append(self.inline(child))
            else:
                flush()
                blocks.append(block)
            if child.tail:
                inline.append(escape(child.tail))
        flush()
        return blocks

    def inline_children(self, element: ET.Element) -> str:
        parts = [escape(element.text or "")]
        for child in element:
            parts.append(self.inline(child))
            parts.append(escape(child.tail or ""))
        return "".join(parts)

    def inline(self, element: ET.Element) -> str:
        tag = element.tag
        if tag == "formula":
            return "$" + text_of(element).strip().strip("$").strip() + "$"
        if tag == "computeroutput":
            return code_span(text_of(element))
        if tag == "bold":
            return f"**{self.inline_children(element)}**"
        if tag in ("emphasis", "italic"):
            return f"*{self.inline_children(element)}*"
        if tag == "ulink":
            url = element.get("url", "")
            m = re.search(r"(articulus_(?:math|implementation)\.pdf)$", url)
            if m:
                url = self.reference.docs_root_href(m.group(1))
            return f"[{self.inline_children(element)}]({url})"
        if tag == "ref":
            return self.reference.link(element.get("refid"), self.inline_children(element))
        if tag in ("linebreak", "sp"):
            return " "
        if tag == "ndash":
            return "–"
        if tag == "mdash":
            return "—"
        if tag == "anchor":
            return ""
        return self.inline_children(element)

    def block(self, element: ET.Element) -> str | None:
        """Markdown for a block-level element inside a paragraph, None for inline ones."""
        tag = element.tag
        if tag == "formula":
            formula = text_of(element).strip()
            if not formula.startswith(("\\[", "\\begin")):
                return None
            if formula.startswith("\\[") and formula.endswith("\\]"):
                formula = formula[2:-2].strip()
            lines = "\n".join(line.strip() for line in formula.split("\n"))
            return lines if lines.startswith("\\begin") else f"$$\n{lines}\n$$"
        if tag in ("itemizedlist", "orderedlist"):
            items = []
            for number, item in enumerate(element.findall("listitem"), 1):
                marker = "- " if tag == "itemizedlist" else f"{number}. "
                body = "\n\n".join(self.blocks(item))
                items.append(marker + indent(body).lstrip())
            loose = any("\n\n" in item for item in items)
            return ("\n\n" if loose else "\n").join(items)
        if tag == "simplesect":
            kind = element.get("kind") or "note"
            if kind == "par":
                title = re.sub(r"\s+", " ", text_of(element.find("title"))).strip() or "Note"
                body = "\n\n".join(self.blocks(element))
                kind_css = PAR_ADMONITION_TYPES.get(title)
                if kind_css and body:
                    return f'!!! {kind_css} "{title}"\n\n' + indent(body)
                return f"**{escape(title)}**\n\n{body}" if body else f"**{escape(title)}**"
            title = SECTION_TITLES.get(kind, kind.capitalize())
            kind_css = "warning" if kind in ("warning", "attention", "deprecated") else "note"
            heading = f"!!! {kind_css}" if title.lower() == kind_css else f'!!! {kind_css} "{title}"'
            if kind == "see":
                body = self.see_also(element)
            else:
                body = "\n\n".join(self.blocks(element))
            return heading + "\n\n" + indent(body) if body else f"**{escape(title)}**"
        if tag == "parameterlist":
            title = {"param": "Parameters", "retval": "Return values", "exception": "Exceptions", "templateparam": "Template parameters"}
            rows = []
            for item in element.findall("parameteritem"):
                names = ", ".join(code_span(text_of(n)) for n in item.iter("parametername"))
                details = " ".join(self.blocks(item.find("parameterdescription")))
                rows.append(f"- {names}: {details}")
            return f"**{title.get(element.get('kind'), 'Parameters')}:**\n\n" + "\n".join(rows)
        if tag == "table":
            rows = []
            for row in element.findall("row"):
                cells = [" ".join(self.blocks(entry)).replace("|", "\\|") for entry in row.findall("entry")]
                rows.append("| " + " | ".join(cells) + " |")
            if not rows:
                return ""
            columns = rows[0].count(" | ") + 1
            return "\n".join([rows[0], "|" + " --- |" * columns] + rows[1:])
        if tag in ("programlisting", "verbatim", "preformatted"):
            if tag == "programlisting":
                lines = ["".join(self.code(line)) for line in element.findall("codeline")]
                code = "\n".join(lines)
            else:
                code = text_of(element).strip("\n")
            return f"```cpp\n{code}\n```"
        return None

    def link_see_text(self, text: str) -> str:
        """Turn C++ symbol names inside @see text into reference links (or inline code)."""
        out: list[str] = []
        pos = 0
        for match in re.finditer(
            r"(?:::)?[A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)*(?:\.[A-Za-z0-9_]+)?",
            text,
        ):
            if match.start() > pos:
                out.append(escape(text[pos : match.start()]))
            token = match.group(0)
            target = self.reference.resolve_symbol(token) if "." not in token else None
            if target is not None:
                out.append(f"[{code_span(token)}]({self.reference.href(*target)})")
            elif "_" in token or "::" in token or token.endswith((".hpp", ".h", ".md")):
                out.append(code_span(token))
            else:
                out.append(escape(token))
            pos = match.end()
        if pos < len(text):
            out.append(escape(text[pos:]))
        return "".join(out)

    def see_also(self, element: ET.Element) -> str:
        paragraphs: list[str] = []
        for para in element.findall("para"):
            parts: list[str] = []
            if para.text:
                parts.append(self.link_see_text(para.text))
            for child in para:
                if child.tag == "computeroutput":
                    raw = text_of(child).strip()
                    target = self.reference.resolve_symbol(raw)
                    if target is not None:
                        parts.append(f"[{code_span(raw)}]({self.reference.href(*target)})")
                    else:
                        parts.append(code_span(raw))
                else:
                    parts.append(self.inline(child))
                if child.tail:
                    parts.append(self.link_see_text(child.tail))
            text = re.sub(r"\s+", " ", "".join(parts)).strip()
            if text:
                paragraphs.append(text)
        return "\n\n".join(paragraphs)

    def code(self, element: ET.Element) -> list[str]:
        parts = [element.text or ""]
        for child in element:
            parts += [" "] if child.tag == "sp" else self.code(child)
            parts.append(child.tail or "")
        return parts


def main() -> None:
    xml_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    reference = Reference(xml_dir)
    reference.write(out_dir)
    print(f"Wrote {len(reference.pages)} pages to {out_dir}")


if __name__ == "__main__":
    main()
