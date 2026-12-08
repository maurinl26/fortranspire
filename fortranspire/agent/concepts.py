"""`concepts` — the cheatsheets, branchées sur l'AST de VOTRE kernel. No LLM.

`docs/concepts/*-cheatsheet.md` explain JAX and gt4py.next in general, to a
reader who already knows which trait they care about. A user who just ran
``fortranspire start`` does not: they have a concrete routine, a concrete
recommended target, and no idea which of the cheatsheet's sections is
*theirs*. This module closes that gap, deterministically:

    trait detected in YOUR routine (Loki AST)
      → what that trait becomes, concretely, in the recommended backend
      → the cheatsheet section to read next

Design choice (documented in the PR): the cheatsheets are long prose
documents whose section boundaries do not line up one-to-one with the
detected traits, and trimming prose automatically would need fragile
heuristics. So the excerpts live here as a small curated table
(``_CARDS``, option *b* of the design brief) — each card is 2-3
sentences aimed at a Fortran engineer who knows neither JAX nor
gt4py.next — and a test keeps the table synchronised with the files it
cites: every referenced section heading must still exist verbatim in
its cheatsheet, or the test fails.

Trait detection reuses the pipeline's own detectors — the purity verdict
from ``functionalize``, the halo scan from ``analyze`` (FORT033), the
branch / connectivity regexes from the GT4Py scorer (FORT032) — so the
explanation can never disagree with what a real port would find.
"""
from __future__ import annotations

from pathlib import Path
from typing import NamedTuple, Optional, Union

from fortranspire.agent.recon import RoutineTarget

Backend = str  # "jax" | "gt4py" — kept loose for the MCP surface

_REPO_ROOT = Path(__file__).resolve().parents[2]


class ConceptCard(NamedTuple):
    """One detected trait → one short, backend-specific explanation."""

    trait: str          # key in _ORDER
    detected: str       # "what the AST saw" — "{e}" is the evidence slot
    becomes: str        # what it becomes in this backend
    source: str         # cheatsheet, relative to docs/concepts/
    heading: str        # the section to read next (verbatim, without ##)


# ── the table (option b) ─────────────────────────────────────────────────────

_CARDS: dict[str, dict[str, ConceptCard]] = {
    "jax": {
        "io": ConceptCard(
            "io",
            "I/O in the routine body (FORT001)",
            "No JAX function can express a side effect — the PRINT/WRITE must "
            "move to the caller before anything ports. Until then the routine "
            "is `blocked` for *both* backends.",
            "jax-gt4py-cheatsheet.md", "What is identical"),
        "save": ConceptCard(
            "save",
            "SAVE attribute (FORT002) — state that persists between calls",
            "JAX cannot hold state between calls: the SAVE variable becomes "
            "an explicit argument, passed in and returned every step "
            "(`threaded` in the purity verdict).",
            "jax-gt4py-cheatsheet.md", "Why they share a front half"),
        "module_state": ConceptCard(
            "module_state",
            "{e} module symbol(s) read without being declared (issue #5)",
            "A JAX function cannot see module globals — each symbol is "
            "promoted to an explicit argument, appended after the declared "
            "ones so the original call signature is preserved.",
            "jax-gt4py-cheatsheet.md", "Why they share a front half"),
        "grid_loop": ConceptCard(
            "grid_loop",
            "{e} nested do-loop(s) over the grid",
            "The loop is not translated — it is *vectorised*: `vx(i,j) + …` "
            "becomes one whole-array `jnp` expression and XLA compiles the "
            "iteration away. You write the rule once, on the full arrays.",
            "jax-gt4py-cheatsheet.md", "1. The grid loop"),
        "stencil_shift": ConceptCard(
            "stencil_shift",
            "neighbour access `{e}` (FORT033)",
            "A shift is plain array indexing in JAX — a slice or `jnp.roll` "
            "on the whole array, with the boundary layers handled by the "
            "driver, exactly the halo your loop bounds already skip.",
            "jax-gt4py-cheatsheet.md", "Side-by-side correspondence"),
        "recurrence": ConceptCard(
            "recurrence",
            "loop-carried dependency (FORT004) — x(k) reads x(k-1)",
            "This loop cannot vectorise: it maps to `jax.lax.scan`, which "
            "threads a carry along the sequential axis — same answer, still "
            "jittable, still differentiable.",
            "jax-gt4py-cheatsheet.md",
            "2. The vertical recurrence — the cleanest analogue"),
        "branch": ConceptCard(
            "branch",
            "data-dependent `IF` branch",
            "`IF (c) THEN` becomes `jnp.where(c, p, q)` — both branches are "
            "evaluated, so an unsafe one must be guarded first. Same "
            "spelling as gt4py.next.",
            "jax-gt4py-cheatsheet.md", "Side-by-side correspondence"),
        "indirect": ConceptCard(
            "indirect",
            "indirect indexing `{e}` — a connectivity-shaped access (FORT032)",
            "A gather: `jnp.take` / fancy indexing. It works, but the mesh "
            "semantics behind the index array are yours to carry — JAX has "
            "no notion of a neighbour table.",
            "jax-gt4py-cheatsheet.md", "3. Reductions"),
        "pure": ConceptCard(
            "pure",
            "pure — no I/O, no SAVE, every effect visible in the "
            "signature (FORT030)",
            "The green case: a plain `def` under `jax.jit`, and `jax.grad` "
            "then gives the exact derivative of your kernel — the reason "
            "to pick JAX over a stencil DSL.",
            "jax-gt4py-cheatsheet.md", "The divergence that decides the target"),
    },
    "gt4py": {
        "io": ConceptCard(
            "io",
            "I/O in the routine body (FORT001)",
            "A field operator cannot do I/O — the statement must move to "
            "the caller; until then the routine does not map (FORT032 "
            "score 0).",
            "gt4py-next-cheatsheet.md", "Correspondence table"),
        "save": ConceptCard(
            "save",
            "SAVE attribute (FORT002) — state that persists between calls",
            "The state must be passed and returned explicitly so the "
            "operator stays pure — that caps the FORT032 score at 3 "
            "(needs a construct).",
            "gt4py-next-cheatsheet.md", "The `FORT032` portability score"),
        "module_state": ConceptCard(
            "module_state",
            "{e} module symbol(s) read without being declared (issue #5)",
            "Module globals are invisible to a field operator — every "
            "symbol is promoted to an explicit argument, exactly as in "
            "the JAX target (same functionalize node).",
            "gt4py-next-patterns.md",
            "4. INTENT → arguments and returns (shared with Phase 2)"),
        "grid_loop": ConceptCard(
            "grid_loop",
            "{e} nested do-loop(s) over the grid",
            "The `do` loop is not translated — it is *removed*. The "
            "`@field_operator` is the rule at one point, and the iteration "
            "domain is applied from outside, at call time. That is the one "
            "mental-model shift of gt4py.next.",
            "gt4py-next-cheatsheet.md", "The one shift, in one line"),
        "stencil_shift": ConceptCard(
            "stencil_shift",
            "neighbour access `{e}` (FORT033)",
            "Your `{e}` becomes a declared `FieldOffset` — e.g. "
            "`sigma_xx(Ioff[-1])`, no index arithmetic — and the driver "
            "restricts the domain by the halo so the boundary layers are "
            "not written.",
            "gt4py-next-patterns.md",
            "5. Neighbour access — the heart of a stencil"),
        "recurrence": ConceptCard(
            "recurrence",
            "loop-carried dependency (FORT004) — x(k) reads x(k-1)",
            "A vertical recurrence maps to `@scan_operator(axis=K)` — same "
            "carry, same direction, same `init` as your loop. Not a plain "
            "field operator, but a first-class construct (score 3).",
            "gt4py-next-patterns.md", "8. Vertical recurrence → `scan_operator`"),
        "branch": ConceptCard(
            "branch",
            "data-dependent `IF` branch",
            "`IF` becomes `where(c, p, q)` — identical spelling to JAX, both "
            "branches evaluated, no `if` inside an operator (score 3).",
            "gt4py-next-patterns.md",
            "6. Conditionals → `where`, never `if`"),
        "indirect": ConceptCard(
            "indirect",
            "indirect indexing `{e}` — a connectivity-shaped access (FORT032)",
            "This is the unstructured connectivity model — "
            "`neighbor_sum(a(E2C), axis=…)` over a connectivity table — the "
            "mature, high-value gt4py.next path (icon4py, Pace). A "
            "construct, not a penalty (score 3).",
            "gt4py-next-patterns.md",
            "7. Unstructured neighbours → connectivity + `neighbor_sum` "
            "(the primary horizontal model)"),
        "pure": ConceptCard(
            "pure",
            "pure — no I/O, no SAVE, every effect visible in the "
            "signature (FORT030)",
            "A clean point-wise or constant-offset stencil — a plain "
            "`@field_operator` (FORT032 score 5). One source, `gtfn_cpu` "
            "or `gtfn_gpu` at call time.",
            "gt4py-next-cheatsheet.md", "Two worked examples"),
    },
}

# Display order: blockers first (they decide "does it map at all"), then
# the shape traits, then the positive verdict.
_ORDER = ("io", "save", "module_state", "recurrence", "branch", "indirect",
          "grid_loop", "stencil_shift", "pure")


# ── trait detection (reuses the pipeline's own detectors) ────────────────────

def _first_shifted_access(source: str, integer_arrays: frozenset[str]) -> str:
    """The first `a(i ± n)`-style subscript, verbatim — the user's own code.

    Reuses the analyze.py halo scanner's regexes (FORT033) so the example
    shown and the halo computed can never disagree.
    """
    from fortranspire.agent.analyze import _SUBSCRIPT_RE, _SHIFT_RE

    stripped = source
    for match in _SUBSCRIPT_RE.finditer(stripped):
        if match.group(1).lower() in integer_arrays:
            continue
        if _SHIFT_RE.search(match.group(2)):
            return match.group(0).replace(" ", "")
    return ""


def detect_traits(
    routine: Union[RoutineTarget, dict],
    kernel: Optional[dict] = None,
) -> list[tuple[str, str]]:
    """Return the ``(trait_key, evidence)`` pairs detected in ``routine``.

    ``routine`` is either a :class:`RoutineTarget` (what ``recon``/``start``
    rank) or a raw parser_phase1 kernel dict (KernelInfo-like). The source
    -level traits (stencil shift, branch, recurrence, indirect indexing)
    need the routine's Fortran text: pass it as ``kernel`` alongside a
    RoutineTarget, or just pass the kernel dict alone.
    """
    # Normalise: RoutineTarget fields, with the kernel dict supplying
    # everything the source scan needs.
    k: dict = {}
    if isinstance(routine, RoutineTarget):
        t = routine
        k = kernel or {}
    else:
        k = dict(routine)
        kernel = kernel or k
        k.setdefault("routine_name", k.get("routine_name", "?"))

        class _T:  # minimal RoutineTarget-shaped view of the dict
            name = k.get("routine_name", "?")
            purity = ""
            has_io = bool(k.get("has_io"))
            has_save = bool(k.get("has_save"))
            n_loops = len(k.get("loops") or [])
            n_free_reads = len(k.get("free_reads") or [])
        t = _T()

    traits: list[tuple[str, str]] = []

    if t.has_io:
        traits.append(("io", "I/O in the routine body"))
    if t.has_save:
        traits.append(("save", "SAVE attribute"))

    n_free = t.n_free_reads or len(k.get("free_reads") or [])
    if n_free:
        traits.append(("module_state", str(n_free)))

    # Source-level traits — only when the routine's Fortran text is at hand.
    src = k.get("fortran_code") or (kernel or {}).get("fortran_code") or ""
    if src:
        if k.get("has_loop_carried_dep"):
            traits.append(("recurrence", "loop-carried dependency"))
        from fortranspire.agent.nodes_gt4py.portability import (
            _BRANCH_RE, _INDIRECT_RE,
        )
        stripped = src
        if _INDIRECT_RE.search(stripped):
            traits.append(("indirect", "a(idx(…))-style indirection"))
        elif _BRANCH_RE.search(stripped):
            traits.append(("branch", "data-dependent IF"))

    if t.n_loops:
        traits.append(("grid_loop", str(t.n_loops)))

    if src:
        from fortranspire.agent.analyze import _gt4py_halo
        integer_arrays = frozenset(
            n.lower() for n, dt in (k.get("arg_dtypes") or {}).items()
            if dt == "integer"
            and (k.get("dimensions") or {}).get(n)  # arrays only, not scalars
        )
        halo = _gt4py_halo(src, integer_arrays)
        if halo:
            traits.append(("stencil_shift", _first_shifted_access(src, integer_arrays)))

    purity = getattr(t, "purity", "") or _dict_purity(k)
    if purity == "pure" and not t.has_io and not t.has_save:
        traits.append(("pure", "pure function"))

    return traits


def _dict_purity(kernel: dict) -> str:
    """Purity verdict for a bare kernel dict (same verdict as recon)."""
    try:
        from fortranspire.agent.recon import _purity
        return _purity(kernel)
    except Exception:  # noqa: BLE001 — a concept blurb never breaks on this
        return ""


# ── rendering ────────────────────────────────────────────────────────────────

def explain_backend_fit(
    routine: Union[RoutineTarget, dict],
    backend: Backend,
    *,
    kernel: Optional[dict] = None,
) -> str:
    """A short, contextual JAX / gt4py.next explanation for a real routine.

    ``routine`` is a :class:`RoutineTarget` (from ``recon``/``start``) or a
    raw kernel dict; ``backend`` is ``"jax"`` or ``"gt4py"``. The result is
    fully deterministic (Loki AST + regexes, zero LLM, zero token):

      * the traits detected in *this* routine (with FORT0xx names),
      * what each becomes concretely in the requested backend,
      * the cheatsheet sections to read next.

    Pass the routine's parsed kernel dict (from ``parser_phase1`` /
    ``recon._analyze_file``) as ``kernel`` — or alone as ``routine`` — to
    also get the source-level traits (stencil shift, branch, recurrence).
    """
    if backend not in _CARDS:
        raise ValueError(f"backend must be 'jax' or 'gt4py', got {backend!r}")

    traits = detect_traits(routine, kernel=kernel)
    name = (
        routine.name if isinstance(routine, RoutineTarget)
        else (routine.get("routine_name") or "?")
    )

    cards = _CARDS[backend]
    lines = [
        f"`{name}` → {'JAX' if backend == 'jax' else 'gt4py.next'} — "
        "the concepts your kernel already contains",
        "",
        "  detected in your Fortran (Loki AST, no LLM):",
    ]
    for key, evidence in traits:
        card = cards.get(key)
        if card is None:
            continue
        lines.append(f"    • {card.detected.format(e=evidence)}")

    lines += ["", "  what each becomes in "
              f"{'JAX' if backend == 'jax' else 'gt4py.next'}:"]
    refs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for key, evidence in traits:
        card = cards.get(key)
        if card is None:
            continue
        lines.append(f"    • {card.detected.format(e=evidence)} → {card.becomes.format(e=evidence)}")
        ref = (card.source, card.heading)
        if ref not in seen:
            seen.add(ref)
            refs.append(ref)

    if refs:
        lines += ["", "  go deeper (the repo's own cheatsheets):"]
        by_file: dict[str, list[str]] = {}
        for source, heading in refs:
            by_file.setdefault(f"docs/concepts/{source}", []).append(f"“{heading}”")
        for path_, headings in by_file.items():
            lines.append(f"    • {path_} — {', '.join(headings)}")

    return "\n".join(lines)


def all_cards() -> list[ConceptCard]:
    """Every card in the table — used by the synchronisation test."""
    return [card for b in ("jax", "gt4py") for card in _CARDS[b].values()]


def cheatsheet_path(card: ConceptCard) -> Path:
    """Absolute path of the cheatsheet a card cites (repo checkout)."""
    return _REPO_ROOT / "docs" / "concepts" / card.source
