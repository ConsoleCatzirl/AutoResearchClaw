from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

EDGE_TYPES: frozenset[str] = frozenset(
    {"grounds", "enables", "instantiates", "validates", "bounds", "synthesizes"}
)

EdgeType = str  # one of the values in EDGE_TYPES


class GroupCycleError(ValueError):
    """A group (transitively) contains itself."""


@dataclass
class Paper:
    id: str
    attrs: dict[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:
        return f"Paper({self.id!r})"


@dataclass
class Group:
    """A named set of paper/group IDs, used as a first-class node in hyperedges."""
    id: str
    members: list[str]

    def __repr__(self) -> str:
        return f"Group({self.id!r}, {self.members})"


@dataclass
class Edge:
    """
    A typed, directed relationship between node sets.

    Both sources and targets are frozensets so one Edge instance can
    represent a hyperedge (e.g. {A, B, C} synthesizes D).
    """
    sources: frozenset[str]
    edge_type: str
    targets: frozenset[str]
    qual: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.edge_type not in EDGE_TYPES:
            raise ValueError(f"Unknown edge type {self.edge_type!r}")

    def __repr__(self) -> str:
        src = sorted(self.sources)
        tgt = sorted(self.targets)
        return f"Edge({src} --{self.edge_type}--> {tgt})"


@dataclass
class ResearchWeb:
    papers: dict[str, Paper] = field(default_factory=dict)
    groups: dict[str, Group] = field(default_factory=dict)
    edges: list[Edge] = field(default_factory=list)

    # ── Mutation ─────────────────────────────────────────────────────

    def add_paper(self, paper: Paper) -> None:
        self._check_new_id(paper.id)
        self.papers[paper.id] = paper

    def add_group(self, group: Group) -> None:
        self._check_new_id(group.id)
        self.groups[group.id] = group

    def _check_new_id(self, id_: str) -> None:
        if self.node_exists(id_):
            raise ValueError(f"Duplicate node id {id_!r}")

    def add_edge(self, edge: Edge) -> None:
        self.edges.append(edge)

    # ── Queries ──────────────────────────────────────────────────────

    def node_exists(self, id_: str) -> bool:
        return id_ in self.papers or id_ in self.groups

    def edges_from(self, node_id: str, edge_type: str | None = None) -> list[Edge]:
        """Edges that name *node_id* literally as a source. Unlike
        :meth:`successors`, this does not look through group membership."""
        return [
            e for e in self.edges
            if node_id in e.sources and (edge_type is None or e.edge_type == edge_type)
        ]

    def edges_to(self, node_id: str, edge_type: str | None = None) -> list[Edge]:
        """Edges that name *node_id* literally as a target. Unlike
        :meth:`predecessors`, this does not look through group membership."""
        return [
            e for e in self.edges
            if node_id in e.targets and (edge_type is None or e.edge_type == edge_type)
        ]

    def edges_of_type(self, edge_type: str) -> list[Edge]:
        return [e for e in self.edges if e.edge_type == edge_type]

    def containing_groups(self, node_id: str) -> set[str]:
        """IDs of every group that (transitively) contains *node_id*."""
        found: set[str] = set()
        frontier = {node_id}
        while frontier:
            nxt = {
                gid for gid, g in self.groups.items()
                if gid not in found and frontier & set(g.members)
            }
            found |= nxt
            frontier = nxt
        return found

    def _incident(self, node_id: str) -> set[str]:
        """*node_id* plus its containing groups: an edge into a group is an
        edge into each paper inside it."""
        return {node_id} | self.containing_groups(node_id)

    def predecessors(self, node_id: str, edge_type: str | None = None) -> set[str]:
        """Source node IDs that have an edge pointing to node_id.

        An edge whose target is a group containing *node_id* counts as an edge
        into *node_id*. Returned IDs are as written in the edge (a group stays
        a group); use :meth:`expand` for the papers behind them.
        """
        incident = self._incident(node_id)
        result: set[str] = set()
        for e in self.edges:
            if edge_type is not None and e.edge_type != edge_type:
                continue
            if e.targets & incident:
                result |= e.sources
        return result

    def successors(self, node_id: str, edge_type: str | None = None) -> set[str]:
        """Target node IDs that node_id has an edge pointing to (group-aware,
        like :meth:`predecessors`)."""
        incident = self._incident(node_id)
        result: set[str] = set()
        for e in self.edges:
            if edge_type is not None and e.edge_type != edge_type:
                continue
            if e.sources & incident:
                result |= e.targets
        return result

    def expand(self, ids: set[str] | frozenset[str]) -> set[str]:
        """Replace every group ID with the papers it contains. IDs that are
        neither a paper nor a group are kept as-is (the validator reports
        them)."""
        out: set[str] = set()
        for id_ in ids:
            try:
                out |= self.resolve_group(id_)
            except KeyError:
                out.add(id_)
        return out

    def blocking(self, node_id: str) -> set[str]:
        """
        Papers that must exist before node_id can be written.
        Follows 'grounds' and 'enables' edges backward transitively,
        expanding groups to the papers they contain.
        """
        visited: set[str] = set()
        queue = list(self.expand(self.predecessors(node_id, "grounds") |
                                 self.predecessors(node_id, "enables")))
        while queue:
            nid = queue.pop()
            if nid in visited:
                continue
            visited.add(nid)
            queue += list(self.expand(self.predecessors(nid, "grounds") |
                                      self.predecessors(nid, "enables")))
        return visited

    def resolve_group(self, id_: str, _path: tuple[str, ...] = ()) -> frozenset[str]:
        """
        Expand a group ID to the frozenset of all paper IDs it contains,
        recursively resolving nested groups. Raises :class:`GroupCycleError`
        for a group that contains itself, and ``KeyError`` for an unknown ID.
        """
        if id_ in self.papers:
            return frozenset({id_})
        if id_ in self.groups:
            if id_ in _path:
                raise GroupCycleError(" -> ".join((*_path, id_)))
            result: set[str] = set()
            for member in self.groups[id_].members:
                result |= self.resolve_group(member, (*_path, id_))
            return frozenset(result)
        raise KeyError(id_)

    # ── Serialization ────────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        return {
            "papers": {k: {"id": v.id, "attrs": v.attrs} for k, v in self.papers.items()},
            "groups": {k: {"id": v.id, "members": v.members} for k, v in self.groups.items()},
            "edges": [
                {
                    "sources": sorted(e.sources),
                    "edge_type": e.edge_type,
                    "targets": sorted(e.targets),
                    "qual": e.qual,
                }
                for e in self.edges
            ],
        }
