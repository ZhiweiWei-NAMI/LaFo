#!/usr/bin/env python3
"""Automatic PDDL domain schema parser for rich semantic text generation.

Parses domain.pddl files to extract structured information about types,
predicates, and actions WITHOUT any domain-specific hardcoding.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Set, Tuple, Optional


@dataclass
class TypeInfo:
    """Information about a PDDL type."""
    name: str
    parent: Optional[str] = None
    children: Set[str] = field(default_factory=set)


@dataclass
class PredicateInfo:
    """Information about a PDDL predicate."""
    name: str
    args: List[Tuple[str, str]]  # [(arg_name, type_name), ...]
    used_in_actions_pre: Set[str] = field(default_factory=set)
    used_in_actions_eff_add: Set[str] = field(default_factory=set)
    used_in_actions_eff_del: Set[str] = field(default_factory=set)


@dataclass
class ActionInfo:
    """Information about a PDDL action."""
    name: str
    params: List[Tuple[str, str]]  # [(param_name, type_name), ...]
    precond_preds: Set[str] = field(default_factory=set)
    effect_add_preds: Set[str] = field(default_factory=set)
    effect_del_preds: Set[str] = field(default_factory=set)


@dataclass
class DomainSchema:
    """Structured representation of a PDDL domain."""
    domain_name: str
    types: Dict[str, TypeInfo]
    predicates: Dict[str, PredicateInfo]
    actions: Dict[str, ActionInfo]
    
    # Derived indices for fast lookup
    type_to_predicates: Dict[str, Set[str]] = field(default_factory=dict)
    predicate_pairs: Set[Tuple[str, str]] = field(default_factory=set)
    
    def build_indices(self):
        """Build derived indices for efficient queries."""
        # type -> predicates that use this type
        self.type_to_predicates.clear()
        for pred_name, pred_info in self.predicates.items():
            for _, arg_type in pred_info.args:
                self.type_to_predicates.setdefault(arg_type, set()).add(pred_name)
        
        # predicate pairs that share types
        self.predicate_pairs.clear()
        pred_list = list(self.predicates.keys())
        for i, p1 in enumerate(pred_list):
            types1 = {t for _, t in self.predicates[p1].args}
            for p2 in pred_list[i+1:]:
                types2 = {t for _, t in self.predicates[p2].args}
                if types1 & types2:  # Share at least one type
                    self.predicate_pairs.add((p1, p2))


def parse_domain_pddl(pddl_path: str) -> DomainSchema:
    """Parse a PDDL domain file into structured schema.
    
    Args:
        pddl_path: Path to domain.pddl file
    
    Returns:
        DomainSchema with types, predicates, and actions
    """
    with open(pddl_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Extract domain name
    domain_match = re.search(r'\(define\s+\(domain\s+([\w-]+)\)', content, re.IGNORECASE)
    domain_name = domain_match.group(1) if domain_match else "unknown"
    
    # Parse types
    types = _parse_types(content)
    
    # Parse predicates
    predicates = _parse_predicates(content)
    
    # Parse actions and link to predicates
    actions = _parse_actions(content, predicates)
    
    schema = DomainSchema(
        domain_name=domain_name,
        types=types,
        predicates=predicates,
        actions=actions,
    )
    schema.build_indices()
    
    return schema


def _parse_types(content: str) -> Dict[str, TypeInfo]:
    """Parse :types block from PDDL content."""
    types: Dict[str, TypeInfo] = {}
    
    # Find :types block
    types_match = re.search(r'\(:types\s+(.*?)(?=\(:|$)', content, re.DOTALL | re.IGNORECASE)
    if not types_match:
        # No explicit types, assume object as root
        types['object'] = TypeInfo(name='object')
        return types
    
    types_block = types_match.group(1)
    
    # Parse type hierarchy: "type1 type2 - parent_type"
    # Also handle simple list: "type1 type2 type3"
    lines = types_block.strip().split('\n')
    current_types = []
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
        
        # Remove comments
        if ';' in line:
            line = line[:line.index(';')]
        
        tokens = line.split()
        i = 0
        while i < len(tokens):
            token = tokens[i]
            if token == '-':
                # Next token is parent type
                if i + 1 < len(tokens):
                    parent = tokens[i + 1]
                    for t in current_types:
                        if t not in types:
                            types[t] = TypeInfo(name=t, parent=parent)
                        else:
                            types[t].parent = parent
                        if parent not in types:
                            types[parent] = TypeInfo(name=parent)
                        types[parent].children.add(t)
                    current_types.clear()
                    i += 2
                else:
                    i += 1
            else:
                current_types.append(token)
                i += 1
    
    # Add remaining types without explicit parent
    for t in current_types:
        if t not in types:
            types[t] = TypeInfo(name=t, parent='object')
    
    # Ensure object type exists
    if 'object' not in types:
        types['object'] = TypeInfo(name='object')
    
    return types


def _parse_predicates(content: str) -> Dict[str, PredicateInfo]:
    """Parse :predicates block from PDDL content."""
    predicates: Dict[str, PredicateInfo] = {}
    
    # Find :predicates block
    pred_match = re.search(r'\(:predicates\s+(.*?)(?=\(:|$)', content, re.DOTALL | re.IGNORECASE)
    if not pred_match:
        return predicates
    
    pred_block = pred_match.group(1)
    
    # Match individual predicates: (pred_name ?arg1 - type1 ?arg2 - type2)
    # Also handle predicates with dashes in names like key-shape
    pred_pattern = re.compile(r'\(([\w-]+)(.*?)\)', re.DOTALL)
    
    for match in pred_pattern.finditer(pred_block):
        pred_name = match.group(1)
        args_str = match.group(2).strip()
        
        args = []
        if args_str:
            # Parse typed arguments: ?x - type
            # Handle both "?x - type" and "?x ?y - type" formats
            arg_tokens = args_str.split()
            i = 0
            pending_args = []  # Args waiting for type
            
            while i < len(arg_tokens):
                token = arg_tokens[i]
                if token.startswith('?'):
                    pending_args.append(token)
                    i += 1
                elif token == '-' and i + 1 < len(arg_tokens):
                    # Type follows
                    arg_type = arg_tokens[i + 1]
                    for arg_name in pending_args:
                        args.append((arg_name, arg_type))
                    pending_args.clear()
                    i += 2
                else:
                    i += 1
            
            # Handle remaining args without explicit type
            for arg_name in pending_args:
                args.append((arg_name, 'object'))
        
        predicates[pred_name] = PredicateInfo(name=pred_name, args=args)
    
    return predicates


def _parse_actions(content: str, predicates: Dict[str, PredicateInfo]) -> Dict[str, ActionInfo]:
    """Parse :action blocks and link predicates to actions."""
    actions: Dict[str, ActionInfo] = {}
    
    # Find all action blocks
    action_pattern = re.compile(
        r'\(:action\s+(\w+)\s+:parameters\s+\((.*?)\)\s+:precondition\s+(.*?):effect\s+(.*?)(?=\(:action|\(:|\Z)',
        re.DOTALL | re.IGNORECASE
    )
    
    for match in action_pattern.finditer(content):
        action_name = match.group(1)
        params_str = match.group(2)
        precond_str = match.group(3)
        effect_str = match.group(4)
        
        # Parse parameters
        params = _parse_params(params_str)
        
        # Extract predicate names from precondition
        precond_preds = _extract_predicate_names(precond_str)
        
        # Extract predicates from effects (add/delete)
        effect_add_preds, effect_del_preds = _extract_effect_predicates(effect_str)
        
        actions[action_name] = ActionInfo(
            name=action_name,
            params=params,
            precond_preds=precond_preds,
            effect_add_preds=effect_add_preds,
            effect_del_preds=effect_del_preds,
        )
        
        # Link back to predicates
        for pred_name in precond_preds:
            if pred_name in predicates:
                predicates[pred_name].used_in_actions_pre.add(action_name)
        for pred_name in effect_add_preds:
            if pred_name in predicates:
                predicates[pred_name].used_in_actions_eff_add.add(action_name)
        for pred_name in effect_del_preds:
            if pred_name in predicates:
                predicates[pred_name].used_in_actions_eff_del.add(action_name)
    
    return actions


def _parse_params(params_str: str) -> List[Tuple[str, str]]:
    """Parse action parameters: ?p1 - type1 ?p2 - type2"""
    params = []
    tokens = params_str.split()
    i = 0
    while i < len(tokens):
        if tokens[i].startswith('?'):
            param_name = tokens[i]
            param_type = 'object'
            if i + 2 < len(tokens) and tokens[i + 1] == '-':
                param_type = tokens[i + 2]
                i += 3
            else:
                i += 1
            params.append((param_name, param_type))
        else:
            i += 1
    return params


def _extract_predicate_names(formula_str: str) -> Set[str]:
    """Extract predicate names from a formula (precondition or effect)."""
    # Match predicate calls: (pred_name ...)
    pred_pattern = re.compile(r'\((\w+)(?:\s+\?[\w-]+)*\)')
    preds = set()
    for match in pred_pattern.finditer(formula_str):
        pred_name = match.group(1)
        # Filter out logical operators
        if pred_name.lower() not in {'and', 'or', 'not', 'forall', 'exists', 'when', 'imply'}:
            preds.add(pred_name)
    return preds


def _extract_effect_predicates(effect_str: str) -> Tuple[Set[str], Set[str]]:
    """Extract add and delete effects from effect formula."""
    add_preds = set()
    del_preds = set()
    
    # Match (not (pred ...)) for deletes
    not_pattern = re.compile(r'\(not\s+\((\w+)(?:\s+\?[\w-]+)*\)\)', re.DOTALL)
    for match in not_pattern.finditer(effect_str):
        del_preds.add(match.group(1))
    
    # Match positive predicates (not inside 'not')
    # Remove all (not ...) blocks first
    effect_no_not = re.sub(r'\(not\s+\([^)]+\)\)', '', effect_str)
    add_preds = _extract_predicate_names(effect_no_not)
    
    return add_preds, del_preds


# Global cache for parsed schemas
_SCHEMA_CACHE: Dict[str, DomainSchema] = {}


def get_domain_schema(domain_name: str, domains_root: str = "classical-domains/classical") -> Optional[DomainSchema]:
    """Get or parse domain schema with caching.
    
    Args:
        domain_name: Name of the domain (e.g., "zenotravel")
        domains_root: Root directory containing domain folders
    
    Returns:
        DomainSchema or None if domain not found
    """
    if domain_name in _SCHEMA_CACHE:
        return _SCHEMA_CACHE[domain_name]
    
    # Find domain.pddl
    domain_path = Path(domains_root) / domain_name / "domain.pddl"
    if not domain_path.exists():
        return None
    
    try:
        schema = parse_domain_pddl(str(domain_path))
        _SCHEMA_CACHE[domain_name] = schema
        return schema
    except Exception as e:
        print(f"[DomainSchema] Failed to parse {domain_name}: {e}")
        return None


def clear_schema_cache():
    """Clear the domain schema cache."""
    _SCHEMA_CACHE.clear()
