"""`concepts` — tests for the kernel-grounded JAX/gt4py.next explanations."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from fortranspire.agent import concepts
from fortranspire.agent.nodes.parser import parser_phase1

FIXTURE = Path("tests/fixtures/doc_kernel.f90")


def _kernels() -> list[dict]:
    state = {
        "fortran_filepath": str(FIXTURE),
        "fortran_code": FIXTURE.read_text(encoding="utf-8"),
        "ast_info": {},
        "kernel_results": [],
        "schema": {},
        "is_program": False,
        "executed_agents": [],
    }
    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()):
        result = parser_phase1(state)
    return result.get("kernel_results", [])


# ── synchronisation: every cited cheatsheet heading must still exist ────────


@pytest.mark.parametrize("card", concepts.all_cards(), ids=lambda c: f"{c.source}:{c.trait}")
def test_card_cites_a_heading_that_still_exists_in_its_cheatsheet(card):
    path = concepts.cheatsheet_path(card)
    assert path.is_file(), f"{path} does not exist"
    headings = [
        re.sub(r"^#+\s*", "", line).strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.startswith("#")
    ]
    assert card.heading in headings, (
        f"{card.trait} ({card.source}) cites heading {card.heading!r}, "
        f"not found verbatim in {path} — update the card or the cheatsheet."
    )


def test_both_backends_have_the_same_trait_keys():
    assert set(concepts._CARDS["jax"]) == set(concepts._CARDS["gt4py"])


# ── rendering on the real fixture ────────────────────────────────────────────


def test_explain_backend_fit_rejects_unknown_backend():
    with pytest.raises(ValueError, match="jax.*gt4py"):
        concepts.explain_backend_fit({"routine_name": "x"}, "fortran")


@pytest.mark.parametrize("backend", ["jax", "gt4py"])
def test_explain_backend_fit_names_the_routine_and_the_backend(backend):
    kernel = _kernels()[0]
    text = concepts.explain_backend_fit(kernel, backend, kernel=kernel)
    assert kernel["routine_name"] in text
    assert ("JAX" if backend == "jax" else "gt4py.next") in text


@pytest.mark.parametrize("backend", ["jax", "gt4py"])
def test_explain_backend_fit_detects_the_stencil_shift_in_the_fixture(backend):
    # doc_kernel.f90's update_vx reads sigma_xx(i-1, j) — a FORT033 shift.
    kernel = next(k for k in _kernels() if k["routine_name"] == "update_vx")
    text = concepts.explain_backend_fit(kernel, backend, kernel=kernel)
    assert "FORT033" in text
    assert "sigma_xx(i-1,j)" in text
    # The {e} placeholder in `becomes` must be substituted, not printed raw.
    assert "{e}" not in text


def test_explain_backend_fit_flags_the_pure_verdict_for_a_clean_stencil():
    kernel = _kernels()[0]
    text = concepts.explain_backend_fit(kernel, "jax", kernel=kernel)
    assert "FORT030" in text
    assert "jax.jit" in text


def test_explain_backend_fit_references_cheatsheets_that_exist_on_disk():
    kernel = _kernels()[0]
    for backend in ("jax", "gt4py"):
        text = concepts.explain_backend_fit(kernel, backend, kernel=kernel)
        for line in text.splitlines():
            if line.strip().startswith("• docs/concepts/"):
                path_part = line.strip().split(" — ")[0].removeprefix("• ")
                assert Path(path_part).is_file(), f"{path_part} referenced but missing"


# ── the Fortran-side precis (backend-agnostic) ───────────────────────────────


def test_fortran_notes_cover_every_trait_both_backends_can_detect():
    all_trait_keys = set(concepts._CARDS["jax"]) | set(concepts._CARDS["gt4py"])
    assert all_trait_keys == set(concepts._FORTRAN_NOTES)


@pytest.mark.parametrize("backend", ["jax", "gt4py"])
def test_explain_backend_fit_grounds_the_pure_stencil_in_fortran_terms(backend):
    # Same fixture, same trait set, independent of which backend is asked
    # for — the Fortran section must not change with `backend`.
    kernel = _kernels()[0]
    text = concepts.explain_backend_fit(kernel, backend, kernel=kernel)
    assert "in Fortran's own terms" in text
    assert "`PURE` procedure attribute" in text
    assert "fortran-lang.org/learn/f95_features/program_units_and_procedures/" in text


def test_fortran_section_is_identical_across_backends_for_the_same_kernel():
    kernel = next(k for k in _kernels() if k["routine_name"] == "update_vx")
    sections = []
    for backend in ("jax", "gt4py"):
        text = concepts.explain_backend_fit(kernel, backend, kernel=kernel)
        start = text.index("in Fortran's own terms")
        end = text.index("what each becomes in")
        sections.append(text[start:end])
    assert sections[0] == sections[1]


@pytest.mark.network
@pytest.mark.parametrize(
    "url",
    sorted({c.official_url for c in concepts.all_cards() if c.official_url}
           | {n.official_url for n in concepts._FORTRAN_NOTES.values()}),
)
def test_cited_official_url_still_resolves(url):
    """Opt-in (`pytest -m network`): catches link rot on cited upstream docs.

    docs.jax.dev and github.com/GridTools/gt4py are outside this repo's
    control — this cannot be a sync test against a local file like the
    cheatsheet one above, only a live HTTP check.
    """
    import urllib.request

    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        assert resp.status < 400, f"{url} returned {resp.status}"
