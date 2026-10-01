from __future__ import annotations

from dataclasses import dataclass

from .model import GroupCycleError, ResearchWeb


@dataclass
class ValidationError:
    message: str
    context: str = ""

    def __str__(self) -> str:
        return self.message + (f" ({self.context})" if self.context else "")


def validate(web: ResearchWeb) -> list[ValidationError]:
    """
    Semantic validation on a parsed ResearchWeb.

    Checks that the grammar cannot catch:
    - Referenced nodes actually exist
    - synthesizes has 2+ sources
    - group members exist
    - no self-edges (groups expanded to their papers)
    - no group that contains itself
    - no cycles through enables/grounds (a hard prerequisite loop, groups
      expanded to their papers)
    """
    errors: list[ValidationError] = []
    errors += _check_references(web)
    errors += _check_synthesizes_arity(web)
    group_cycles = _check_group_cycles(web)
    errors += group_cycles
    errors += _check_group_members(web)
    if not group_cycles:
        # Expanding a cyclic group would not terminate; the cycle error
        # above is the actionable one.
        errors += _check_self_edges(web)
        errors += _check_enables_grounds_cycles(web)
    return errors


# ── Individual checks ────────────────────────────────────────────────────────

def _check_references(web: ResearchWeb) -> list[ValidationError]:
    errors: list[ValidationError] = []
    for edge in web.edges:
        for node_id in edge.sources | edge.targets:
            if not web.node_exists(node_id):
                errors.append(ValidationError(
                    f"Unknown node '{node_id}'",
                    f"in {edge.edge_type} edge",
                ))
    return errors


def _check_synthesizes_arity(web: ResearchWeb) -> list[ValidationError]:
    errors: list[ValidationError] = []
    for edge in web.edges:
        if edge.edge_type != "synthesizes":
            continue
        # Expand groups so a set containing a group counts as that group's constituent papers.
        try:
            resolved = frozenset().union(*(web.resolve_group(s) for s in edge.sources))
        except (KeyError, GroupCycleError):
            resolved = edge.sources  # unknown ref / cycle; reported by its own check
        if len(resolved) < 2:
            errors.append(ValidationError(
                "synthesizes requires at least 2 sources",
                f"sources: {sorted(edge.sources)}",
            ))
    return errors


def _check_group_cycles(web: ResearchWeb) -> list[ValidationError]:
    errors: list[ValidationError] = []
    for gid in web.groups:
        try:
            web.resolve_group(gid)
        except GroupCycleError as exc:
            errors.append(ValidationError(f"Group '{gid}' contains itself", str(exc)))
        except KeyError:
            pass  # unknown member; _check_group_members reports it
    return errors


def _check_self_edges(web: ResearchWeb) -> list[ValidationError]:
    errors: list[ValidationError] = []
    for edge in web.edges:
        overlap = web.expand(edge.sources) & web.expand(edge.targets)
        if overlap:
            errors.append(ValidationError(
                f"Self-edge: {sorted(overlap)} appear in both sources and targets",
                f"edge type: {edge.edge_type}",
            ))
    return errors


def _check_group_members(web: ResearchWeb) -> list[ValidationError]:
    errors: list[ValidationError] = []
    for gid, group in web.groups.items():
        for member in group.members:
            if not web.node_exists(member):
                errors.append(ValidationError(
                    f"Group '{gid}' references unknown member '{member}'"
                ))
    return errors


def _check_enables_grounds_cycles(web: ResearchWeb) -> list[ValidationError]:
    """
    Detect cycles through 'enables' and 'grounds' edges, which represent
    hard prerequisites — a cycle would mean A must exist before B and B
    before A, which is unsatisfiable.
    """
    errors: list[ValidationError] = []
    prereq_types = {"enables", "grounds"}

    # Build adjacency over papers, with groups expanded to their members, so
    # a cycle that runs through a group is found. Unknown refs are kept so
    # the check doesn't crash when the ref check already caught them.
    adj: dict[str, set[str]] = {p: set() for p in web.papers}
    for edge in web.edges:
        if edge.edge_type in prereq_types:
            for src in web.expand(edge.sources):
                for tgt in web.expand(edge.targets):
                    adj.setdefault(src, set()).add(tgt)
                    adj.setdefault(tgt, set())  # ensure tgt is a key

    # Kahn's algorithm for cycle detection
    in_degree: dict[str, int] = {n: 0 for n in adj}
    for deps in adj.values():
        for dep in deps:
            in_degree[dep] += 1

    queue = [n for n, d in in_degree.items() if d == 0]
    visited = 0
    while queue:
        n = queue.pop()
        visited += 1
        for dep in adj.get(n, set()):
            in_degree[dep] -= 1
            if in_degree[dep] == 0:
                queue.append(dep)

    if visited < len(adj):
        errors.append(ValidationError(
            "Cycle detected in enables/grounds edges — unsatisfiable prerequisites"
        ))
    return errors
