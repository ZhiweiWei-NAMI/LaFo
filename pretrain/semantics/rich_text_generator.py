#!/usr/bin/env python3
"""Automatic rich semantic text generation from domain structure.

Generates descriptive text for predicates, objects, and edges based on
domain schema and current state graph, WITHOUT any predicate-specific templates.
"""
from typing import Dict, List, Set, Tuple, Optional
from collections import defaultdict

from pretrain.graph_build.hetero_graph import StateGraph, Relation
from pretrain.semantics.domain_schema import DomainSchema


# Text length limits (in tokens, approximate)
MAX_PREDICATE_TEXT_LEN = 200  # ~200 words
MAX_OBJECT_TEXT_LEN = 150
MAX_EDGE_TEXT_LEN = 100


def truncate_text(text: str, max_words: int) -> str:
    """Truncate text to max words."""
    words = text.split()
    if len(words) <= max_words:
        return text
    return ' '.join(words[:max_words]) + '...'


def make_predicate_rich_text(
    pred_name: str,
    param_types: List[str],
    schema: DomainSchema,
    state_graph: Optional[StateGraph] = None,
    instance_params: Optional[List[Tuple[str, str]]] = None,
) -> str:
    """Generate rich semantic text for a predicate from domain structure.
    
    Args:
        pred_name: Predicate name (e.g., "at")
        param_types: List of parameter types (e.g., ["locatable", "city"])
        schema: Domain schema
        state_graph: Current state graph (optional, for instance context)
        instance_params: Specific instance parameters [(type, obj_name), ...]
    
    Returns:
        Rich descriptive text
    """
    if pred_name not in schema.predicates:
        # Fallback for unknown predicates
        return f"{pred_name}({','.join(param_types)})"
    
    pred_info = schema.predicates[pred_name]
    parts = []
    
    # 1. Basic signature
    arg_desc = ', '.join([f"{arg_type}" for _, arg_type in pred_info.args])
    parts.append(f"Predicate '{pred_name}' with arguments ({arg_desc}).")
    
    # 2. Type relationships
    type_contexts = []
    for i, (_, arg_type) in enumerate(pred_info.args):
        related_preds = schema.type_to_predicates.get(arg_type, set())
        other_preds = [p for p in related_preds if p != pred_name]
        if other_preds:
            other_str = ', '.join(sorted(other_preds)[:5])  # Limit to 5
            if len(other_preds) > 5:
                other_str += f" and {len(other_preds)-5} more"
            type_contexts.append(f"Type '{arg_type}' (arg {i}) also appears in: {other_str}")
    
    if type_contexts:
        parts.append(' '.join(type_contexts[:2]))  # Limit to 2 types
    
    # 3. Action roles
    action_roles = []
    if pred_info.used_in_actions_pre:
        pre_actions = ', '.join(sorted(pred_info.used_in_actions_pre)[:4])
        if len(pred_info.used_in_actions_pre) > 4:
            pre_actions += f" +{len(pred_info.used_in_actions_pre)-4}"
        action_roles.append(f"precondition in actions: {pre_actions}")
    
    if pred_info.used_in_actions_eff_add:
        add_actions = ', '.join(sorted(pred_info.used_in_actions_eff_add)[:3])
        if len(pred_info.used_in_actions_eff_add) > 3:
            add_actions += f" +{len(pred_info.used_in_actions_eff_add)-3}"
        action_roles.append(f"added by: {add_actions}")
    
    if pred_info.used_in_actions_eff_del:
        del_actions = ', '.join(sorted(pred_info.used_in_actions_eff_del)[:3])
        if len(pred_info.used_in_actions_eff_del) > 3:
            del_actions += f" +{len(pred_info.used_in_actions_eff_del)-3}"
        action_roles.append(f"deleted by: {del_actions}")
    
    if action_roles:
        parts.append(f"Used as {'; '.join(action_roles)}.")
    
    # 4. Instance context (if provided)
    if instance_params:
        obj_strs = [f"{obj_name}:{obj_type}" for obj_type, obj_name in instance_params]
        parts.append(f"Instance: {pred_name}({', '.join(obj_strs)}).")
    
    # 5. Related predicates (share types)
    related = []
    for p1, p2 in schema.predicate_pairs:
        if p1 == pred_name:
            related.append(p2)
        elif p2 == pred_name:
            related.append(p1)
    if related:
        related_str = ', '.join(sorted(related)[:5])
        if len(related) > 5:
            related_str += f" +{len(related)-5}"
        parts.append(f"Related predicates: {related_str}.")
    
    text = ' '.join(parts)
    return truncate_text(text, MAX_PREDICATE_TEXT_LEN)


def make_object_rich_text(
    obj_type: str,
    obj_name: str,
    schema: DomainSchema,
    state_graph: StateGraph,
    max_hops: int = 2,
) -> str:
    """Generate rich semantic text for an object with multi-hop context.
    
    Args:
        obj_type: Object type (e.g., "person")
        obj_name: Object name (e.g., "person0")
        schema: Domain schema
        state_graph: Current state graph
        max_hops: Maximum hops for neighborhood exploration
    
    Returns:
        Rich descriptive text
    """
    parts = []
    
    # 1. Basic info
    parts.append(f"Object '{obj_name}' of type '{obj_type}'.")
    
    # 2. Type context
    if obj_type in schema.type_to_predicates:
        type_preds = schema.type_to_predicates[obj_type]
        pred_str = ', '.join(sorted(type_preds)[:6])
        if len(type_preds) > 6:
            pred_str += f" +{len(type_preds)-6}"
        parts.append(f"Type '{obj_type}' participates in predicates: {pred_str}.")
    
    # 3. Direct relations (1-hop)
    direct_rels = []
    neighbor_objs = set()
    neighbor_types = set()
    
    for rel in state_graph.relations:
        for i, (param_type, param_name) in enumerate(rel.params):
            if param_name == obj_name:
                # This object participates in this relation
                other_objs = [(t, n) for j, (t, n) in enumerate(rel.params) if j != i]
                if other_objs:
                    neighbor_objs.update(other_objs)
                    neighbor_types.update([t for t, _ in other_objs])
                direct_rels.append((rel.pred, i, other_objs))
    
    if direct_rels:
        rel_summary = []
        for pred, arg_idx, others in direct_rels[:5]:  # Limit to 5
            other_str = ', '.join([f"{n}:{t}" for t, n in others[:2]])
            if len(others) > 2:
                other_str += f" +{len(others)-2}"
            rel_summary.append(f"{pred}[arg{arg_idx}]→({other_str})")
        
        parts.append(f"Direct relations: {'; '.join(rel_summary)}.")
    
    # 4. Multi-hop context (2-hop)
    if max_hops >= 2 and neighbor_objs:
        second_hop_preds = set()
        second_hop_types = set()
        
        for neighbor_type, neighbor_name in list(neighbor_objs)[:10]:  # Limit neighbors
            for rel in state_graph.relations:
                for param_type, param_name in rel.params:
                    if param_name == neighbor_name:
                        second_hop_preds.add(rel.pred)
                        second_hop_types.update([t for t, _ in rel.params])
        
        # Remove already seen
        second_hop_preds -= {r[0] for r in direct_rels}
        second_hop_types -= neighbor_types
        second_hop_types.discard(obj_type)
        
        if second_hop_preds or second_hop_types:
            hop_parts = []
            if second_hop_types:
                type_str = ', '.join(sorted(second_hop_types)[:5])
                if len(second_hop_types) > 5:
                    type_str += f" +{len(second_hop_types)-5}"
                hop_parts.append(f"types: {type_str}")
            if second_hop_preds:
                pred_str = ', '.join(sorted(second_hop_preds)[:5])
                if len(second_hop_preds) > 5:
                    pred_str += f" +{len(second_hop_preds)-5}"
                hop_parts.append(f"predicates: {pred_str}")
            
            parts.append(f"2-hop context: {'; '.join(hop_parts)}.")
    
    text = ' '.join(parts)
    return truncate_text(text, MAX_OBJECT_TEXT_LEN)


def make_edge_rich_text(
    src_type: str,
    arg_idx: int,
    pred_name: str,
    schema: DomainSchema,
    instance_obj: Optional[str] = None,
) -> str:
    """Generate rich semantic text for an edge (object -> relation).
    
    Args:
        src_type: Source object type
        arg_idx: Argument index in predicate
        pred_name: Predicate name
        schema: Domain schema
        instance_obj: Specific object name (optional)
    
    Returns:
        Rich descriptive text
    """
    parts = []
    
    # 1. Basic edge description
    if instance_obj:
        parts.append(f"Edge from object '{instance_obj}' (type '{src_type}')")
    else:
        parts.append(f"Edge from type '{src_type}'")
    
    parts.append(f"as argument {arg_idx} of predicate '{pred_name}'.")
    
    # 2. Predicate signature
    if pred_name in schema.predicates:
        pred_info = schema.predicates[pred_name]
        arg_types = [t for _, t in pred_info.args]
        parts.append(f"Predicate signature: {pred_name}({', '.join(arg_types)}).")
        
        # 3. Action context (brief)
        action_summary = []
        if pred_info.used_in_actions_pre:
            action_summary.append(f"precond in {len(pred_info.used_in_actions_pre)} actions")
        if pred_info.used_in_actions_eff_add:
            action_summary.append(f"added by {len(pred_info.used_in_actions_eff_add)} actions")
        if pred_info.used_in_actions_eff_del:
            action_summary.append(f"deleted by {len(pred_info.used_in_actions_eff_del)} actions")
        
        if action_summary:
            parts.append(f"Action roles: {', '.join(action_summary)}.")
    
    text = ' '.join(parts)
    return truncate_text(text, MAX_EDGE_TEXT_LEN)


def enrich_graph_semantics(
    data,  # HeteroData
    state_graph: StateGraph,
    schema: DomainSchema,
) -> None:
    """Enrich HeteroData with rich semantic text (in-place).
    
    Args:
        data: PyG HeteroData object
        state_graph: Current state graph
        schema: Domain schema
    """
    # Build object name -> type mapping
    obj_to_type: Dict[str, str] = {}
    for obj_type, obj_names in state_graph.objects.by_type.items():
        for obj_name in obj_names:
            obj_to_type[obj_name] = obj_type
    
    # Build relation lookup by node type
    rels_by_pred: Dict[str, List[Relation]] = defaultdict(list)
    for rel in state_graph.relations:
        rels_by_pred[rel.pred].append(rel)
    
    # 1. Enrich object node names
    for ntype in data.node_types:
        if ntype.startswith('rel_') or ntype in ['global', 'goal']:
            continue
        
        if not hasattr(data[ntype], 'name'):
            continue
        
        # Replace simple type names with rich descriptions
        new_names = []
        for i, old_name in enumerate(data[ntype].name):
            # Get actual object name from id_idx if available
            obj_name = None
            if hasattr(data[ntype], 'id_idx') and i < len(data[ntype].id_idx):
                # id_idx maps to object list
                obj_list = state_graph.objects.by_type.get(ntype, [])
                idx = data[ntype].id_idx[i]
                if 0 <= idx < len(obj_list):
                    obj_name = obj_list[idx]
            
            if obj_name:
                rich_text = make_object_rich_text(ntype, obj_name, schema, state_graph)
            else:
                # Fallback: just type description
                rich_text = f"Type '{ntype}'"
                if ntype in schema.type_to_predicates:
                    preds = ', '.join(sorted(schema.type_to_predicates[ntype])[:5])
                    rich_text += f" participates in: {preds}"
            
            new_names.append(rich_text)
        
        data[ntype].name = new_names
    
    # 2. Enrich relation node names
    for ntype in data.node_types:
        if not ntype.startswith('rel_'):
            continue
        
        if not hasattr(data[ntype], 'name'):
            continue
        
        # Extract predicate name from node type: rel_<pred>_s or rel_<pred>_cand
        parts = ntype.split('_')
        if len(parts) >= 3:
            pred_name = '_'.join(parts[1:-1])  # Handle predicates with underscores
        else:
            continue
        
        # Get relations for this predicate
        pred_rels = rels_by_pred.get(pred_name, [])
        
        new_names = []
        for i, old_name in enumerate(data[ntype].name):
            # Try to match to specific relation instance
            instance_params = None
            if i < len(pred_rels):
                instance_params = pred_rels[i].params
            
            # Get param types from schema
            param_types = []
            if pred_name in schema.predicates:
                param_types = [t for _, t in schema.predicates[pred_name].args]
            
            rich_text = make_predicate_rich_text(
                pred_name,
                param_types,
                schema,
                state_graph,
                instance_params,
            )
            new_names.append(rich_text)
        
        data[ntype].name = new_names
    
    # 3. Enrich edge text
    for etype in data.edge_types:
        src_type, rel_name, dst_type = etype
        
        if not dst_type.startswith('rel_'):
            continue
        
        if not hasattr(data[etype], 'edge_text'):
            continue
        
        # Extract predicate name
        parts = dst_type.split('_')
        if len(parts) >= 3:
            pred_name = '_'.join(parts[1:-1])
        else:
            continue
        
        # Extract arg index from relation name: arg0, arg1, ...
        arg_idx = -1
        if rel_name.startswith('arg'):
            try:
                arg_idx = int(rel_name[3:])
            except ValueError:
                pass
        
        new_edge_texts = []
        for i, old_text in enumerate(data[etype].edge_text):
            # Try to get specific object name from edge index
            instance_obj = None
            if hasattr(data[etype], 'edge_index') and i < data[etype].edge_index.size(1):
                src_idx = data[etype].edge_index[0, i].item()
                # Map back to object name (complex, skip for now)
                instance_obj = None
            
            rich_text = make_edge_rich_text(
                src_type,
                arg_idx,
                pred_name,
                schema,
                instance_obj,
            )
            new_edge_texts.append(rich_text)
        
        data[etype].edge_text = new_edge_texts
