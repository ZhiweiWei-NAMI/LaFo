"""Domain-agnostic heterogeneous graph data structures.

This module provides framework-agnostic containers for representing
PDDL-like states as heterogeneous graphs. No domain-specific logic.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional


@dataclass
class ObjSet:
    """Collection of typed objects."""
    by_type: Dict[str, List[str]]  # type -> list of object names


@dataclass
class Relation:
    """A grounded predicate (relation instance).
    
    Attributes:
        pred: Predicate name (e.g., "at", "connected", "fuel-level")
        params: List of (type, name) tuples for each argument
        numeric_slots: Optional numeric values associated with this relation
                      (e.g., [distance, fuel_cost, time] for a "connected" edge)
        schema_text: Optional human-readable schema description for TextEncoder
    """
    pred: str
    params: List[Tuple[str, str]]
    numeric_slots: Tuple[float, ...] = field(default_factory=tuple)
    schema_text: Optional[str] = None
    
    def get_schema_text(self) -> str:
        """Generate schema text for semantic encoding."""
        if self.schema_text is not None:
            return self.schema_text
        param_types = ",".join([t for t, _ in self.params])
        return f"{self.pred}({param_types})"


@dataclass
class StateGraph:
    """A state represented as a heterogeneous graph.
    
    Attributes:
        objects: Typed objects in the state
        relations: Grounded predicates (relations between objects)
    """
    objects: ObjSet
    relations: List[Relation]


def diff_relations(s: StateGraph, sp: StateGraph) -> Tuple[List[Relation], List[Relation]]:
    """Compute relation differences between two states.
    
    Args:
        s: Source state
        sp: Target state (s')
    
    Returns:
        (adds, dels): Relations added in sp, relations deleted from s
    """
    def key(r: Relation) -> Tuple:
        return (r.pred, tuple(r.params))
    set_s = {key(r) for r in s.relations}
    set_p = {key(r) for r in sp.relations}
    adds = [r for r in sp.relations if key(r) not in set_s]
    dels = [r for r in s.relations if key(r) not in set_p]
    return adds, dels


def merge_objects(s: StateGraph, sp: StateGraph) -> Dict[str, List[str]]:
    """Merge objects from two states (union)."""
    by_type: Dict[str, List[str]] = {}
    seen: set = set()
    
    for graph in [s, sp]:
        for t, objs in graph.objects.by_type.items():
            if t not in by_type:
                by_type[t] = []
            for name in objs:
                if (t, name) not in seen:
                    by_type[t].append(name)
                    seen.add((t, name))
    
    return by_type
