"""Domain-agnostic PyG HeteroData graph builder.

Builds heterogeneous graphs from StateGraph objects for pretraining.
No domain-specific logic - works with any PDDL-like domain.
"""
from typing import Dict, List, Tuple, Optional
import random

import torch
from torch_geometric.data import HeteroData

from pretrain.graph_build.hetero_graph import StateGraph, Relation, diff_relations, merge_objects
from pretrain.semantics.domain_schema import get_domain_schema
from pretrain.semantics.rich_text_generator import enrich_graph_semantics


# Default number of numeric slots for edge features
DEFAULT_NUM_SLOTS = 3


class PygGraphBuilder:
    """Build HeteroData graphs from StateGraph transitions.
    
    Architecture:
    - Object nodes: one node type per object type (e.g., "uav", "location")
    - Relation nodes: one node type per predicate with suffix _s (current state) or _cand (candidates)
    - Edges: (object_type, arg{idx}, relation_type) connecting objects to relations
    - Features: text names for semantic encoding, numeric_slots for edge features
    
    Task C candidates use negative sampling:
    - Positive samples: relations truly added in s' (label=1)
    - Negative samples: random relations not in s or s' (label=0)
    This prevents information leakage from directly exposing s' structure.
    
    No domain-specific code. Works with any StateGraph.
    """

    def __init__(
        self,
        mask_ratio: float = 0.35,
        num_numeric_slots: int = DEFAULT_NUM_SLOTS,
        neg_sample_ratio: float = 1.0,
        seed: int = 42,
    ):
        """
        Args:
            mask_ratio: Fraction of relation nodes to mask for Task A
            num_numeric_slots: Number of numeric slots per edge (for GINE edge features)
            neg_sample_ratio: Ratio of negative to positive samples for Task C candidates
            seed: Random seed for reproducibility
        """
        self.mask_ratio = mask_ratio
        self.num_numeric_slots = num_numeric_slots
        self.neg_sample_ratio = neg_sample_ratio
        self.rng = random.Random(seed)

    def _ensure_node_store(self, data: HeteroData, ntype: str):
        if ntype not in data.node_types:
            data[ntype].x = torch.empty((0, 1), dtype=torch.float32)  # placeholder
        # Always ensure name and id_idx exist (may be added by different code paths)
        if not hasattr(data[ntype], 'name'):
            data[ntype].name = []  # list of text names for semantic encoding
        if not hasattr(data[ntype], 'id_idx'):
            data[ntype].id_idx = []  # local indices for ID embedding
        return data[ntype]

    def _add_objects(self, data: HeteroData, by_type: Dict[str, List[str]]):
        name2idx: Dict[Tuple[str, str], int] = {}
        # Sort types for deterministic order
        for t in sorted(by_type.keys()):
            objs = by_type[t]
            if not objs:
                continue
            
            # Sort objects by name for deterministic index mapping across states
            objs = sorted(objs)
            
            # placeholder x; model will use text names
            x = torch.zeros((len(objs), 1), dtype=torch.float32)
            self._ensure_node_store(data, t)
            start = data[t].x.shape[0]
            data[t].x = torch.cat([data[t].x, x], dim=0)
            
            # Use TYPE NAME as semantic text (not instance ID)
            # This provides meaningful semantic input to frozen text encoder
            type_names = [t for _ in objs]  # e.g., ['person', 'person', ...]
            data[t].name.extend(type_names)
            
            # Store local indices for learnable ID embedding (preserves instance distinction)
            local_indices = list(range(len(objs)))
            data[t].id_idx.extend(local_indices)
            
            for i, name in enumerate(objs):
                name2idx[(t, name)] = start + i
        return name2idx

    def _add_relations(
        self,
        data: HeteroData,
        rels: List[Relation],
        name2idx: Dict[Tuple[str, str], int],
        suffix: str,
        add_label_name: Optional[str] = None,
        add_labels: Optional[Dict[Tuple[str, Tuple[Tuple[str, str], ...]], int]] = None,
    ):
        """Add relation nodes and edges to the graph.
        
        Args:
            data: HeteroData to modify
            rels: List of Relation objects
            name2idx: Mapping from (type, name) to node index
            suffix: "s" for current state, "cand" for candidate relations
            add_label_name: Optional label field name (e.g., "y_del", "y_add")
            add_labels: Optional dict mapping relation keys to labels
        """
        rng = random.Random()
        
        # Group relations by predicate
        by_pred: Dict[str, List[Relation]] = {}
        for r in rels:
            by_pred.setdefault(r.pred, []).append(r)
        
        rel_node_indices: Dict[Tuple[str, int], int] = {}
        
        for pred, lst in by_pred.items():
            rtype = f"rel_{pred}_{suffix}"
            self._ensure_node_store(data, rtype)
            
            # Node features: placeholder zeros; model uses name
            x = torch.zeros((len(lst), 1), dtype=torch.float32)
            start = data[rtype].x.shape[0]
            data[rtype].x = torch.cat([data[rtype].x, x], dim=0)
            
            # Store schema text for semantic encoding (uses Relation.get_schema_text())
            for rel in lst:
                data[rtype].name.append(rel.get_schema_text())
            
            # Optional labels (Task C)
            if add_label_name is not None:
                ys = torch.zeros(len(lst), dtype=torch.float32)
                if add_labels:
                    for i, r in enumerate(lst):
                        key = (r.pred, tuple(r.params))
                        if add_labels.get(key, 0) == 1:
                            ys[i] = 1.0
                data[rtype][add_label_name] = torch.cat([
                    data[rtype].get(add_label_name, torch.zeros(0)), ys
                ], dim=0)
            
            # Task A: masking on _s relations
            if suffix == "s":
                m = torch.zeros(len(lst), dtype=torch.bool)
                k = max(1, int(len(lst) * self.mask_ratio)) if (len(lst) > 0 and self.mask_ratio > 0) else 0
                if k > 0:
                    idxs = list(range(len(lst)))
                    rng.shuffle(idxs)
                    for j in idxs[:k]:
                        m[j] = True
                data[rtype]["y_mask"] = torch.cat([
                    data[rtype].get("y_mask", torch.zeros(0, dtype=torch.bool)), m
                ], dim=0)
            
            # Build edges from relation params to objects
            for i, r in enumerate(lst):
                ridx = start + i
                for arg_idx, (t, name) in enumerate(r.params):
                    if (t, name) not in name2idx:
                        continue  # Skip if object not in graph
                    src_idx = name2idx[(t, name)]
                    
                    # 1. Forward Edge: Object -> Relation (ArgN)
                    # This allows Relation to aggregate info from its arguments
                    etype = (t, f"arg{arg_idx}", rtype)
                    
                    if etype not in data.edge_types:
                        data[etype].edge_index = torch.empty((2, 0), dtype=torch.long)
                        data[etype].edge_attr = torch.empty((0, self.num_numeric_slots), dtype=torch.float32)
                        data[etype].edge_text = []
                    
                    ei = data[etype].edge_index
                    new_e = torch.tensor([[src_idx], [ridx]], dtype=torch.long)
                    data[etype].edge_index = torch.cat([ei, new_e], dim=1)
                    
                    # Add numeric/text features
                    if r.numeric_slots:
                        slots = list(r.numeric_slots)
                        while len(slots) < self.num_numeric_slots:
                            slots.append(0.0)
                        slots = slots[:self.num_numeric_slots]
                    else:
                        slots = [0.0] * self.num_numeric_slots
                    edge_feat = torch.tensor([slots], dtype=torch.float32)
                    data[etype].edge_attr = torch.cat([data[etype].edge_attr, edge_feat], dim=0)
                    data[etype].edge_text.append(r.get_schema_text())

                    # 2. Reverse Edge: Relation -> Object (RevArgN)
                    # ONLY for _s relations (Active). 
                    # Candidates (_cand) should NOT affect object state.
                    if suffix == "s":
                        rev_etype = (rtype, f"rev_arg{arg_idx}", t)
                        
                        if rev_etype not in data.edge_types:
                            data[rev_etype].edge_index = torch.empty((2, 0), dtype=torch.long)
                            # Reverse edges don't need rich features, but we keep consistency
                            data[rev_etype].edge_attr = torch.empty((0, self.num_numeric_slots), dtype=torch.float32)
                            data[rev_etype].edge_text = []
                        
                        rev_ei = data[rev_etype].edge_index
                        rev_new_e = torch.tensor([[ridx], [src_idx]], dtype=torch.long)
                        data[rev_etype].edge_index = torch.cat([rev_ei, rev_new_e], dim=1)
                        data[rev_etype].edge_attr = torch.cat([data[rev_etype].edge_attr, edge_feat], dim=0)
                        data[rev_etype].edge_text.append(r.get_schema_text())
            
            for i in range(len(lst)):
                rel_node_indices[(rtype, start + i)] = start + i
        
        return rel_node_indices

    def _goal_to_text(self, goal_graph: StateGraph) -> str:
        """Convert goal StateGraph to text representation."""
        schemas = [rel.get_schema_text() for rel in goal_graph.relations]
        return " & ".join(sorted(schemas))
    
    def _generate_negative_samples(
        self,
        s: StateGraph,
        sp: StateGraph,
        adds: List[Relation],
        name2idx: Dict[Tuple[str, str], int],
        num_negatives: int,
    ) -> List[Relation]:
        """Generate negative sample relations (not in s or s').
        
        Args:
            s: Current state
            sp: Next state
            adds: True positive additions (for reference, not used directly)
            name2idx: Object name to index mapping
            num_negatives: Number of negative samples to generate
        
        Returns:
            List of negative Relation objects
        """
        # 1. Build set of existing relation keys for fast lookup
        existing_keys: set = set()
        for r in s.relations:
            existing_keys.add((r.pred, tuple(r.params)))
        for r in sp.relations:
            existing_keys.add((r.pred, tuple(r.params)))
        
        # 2. Extract predicate schemas from existing relations
        # pred -> set of (arg_type_0, arg_type_1, ...) tuples
        pred_schemas: Dict[str, set] = {}
        for r in s.relations + sp.relations:
            arg_types = tuple(t for t, _ in r.params)
            pred_schemas.setdefault(r.pred, set()).add(arg_types)
        
        if not pred_schemas:
            return []  # No predicates to sample from
        
        # 3. Build object pool by type
        objects_by_type: Dict[str, List[str]] = {}
        for (t, name) in name2idx.keys():
            objects_by_type.setdefault(t, []).append(name)
        
        # 3b. Pre-filter predicate schemas to avoid invalid samples
        pred_to_arg_types: Dict[str, List[Tuple[Tuple[str, ...], List[List[str]]]]] = {}
        for pred, schema_set in pred_schemas.items():
            valid_schemas: List[Tuple[Tuple[str, ...], List[List[str]]]] = []
            for arg_types in schema_set:
                pools: List[List[str]] = []
                valid = True
                for t in arg_types:
                    pool = objects_by_type.get(t)
                    if not pool:
                        valid = False
                        break
                    pools.append(pool)
                if valid:
                    valid_schemas.append((arg_types, pools))
            if valid_schemas:
                pred_to_arg_types[pred] = valid_schemas
        
        if not pred_to_arg_types:
            return []
        
        # 4. Generate negative samples
        negatives: List[Relation] = []
        attempts = 0
        max_attempts = num_negatives * 20  # Allow many attempts for sparse domains
        
        pred_list = list(pred_to_arg_types.keys())
        
        while len(negatives) < num_negatives and attempts < max_attempts:
            attempts += 1
            
            # Random predicate
            pred = self.rng.choice(pred_list)
            arg_types, pools = self.rng.choice(pred_to_arg_types[pred])
            
            # Random arguments of matching types
            params: List[Tuple[str, str]] = []
            for t, pool in zip(arg_types, pools):
                obj = self.rng.choice(pool)
                params.append((t, obj))
            
            # Check not already existing
            key = (pred, tuple(params))
            if key in existing_keys:
                continue
            
            # Add as negative sample
            existing_keys.add(key)  # Prevent duplicates
            neg_rel = Relation(pred=pred, params=params)
            negatives.append(neg_rel)
        
        return negatives
    
    def _generate_nsp_candidates(
        self,
        s: StateGraph,
        name2idx: Dict[Tuple[str, str], int],
        max_negatives: int = 2000,
        neg_ratio: Optional[float] = None,
    ) -> Tuple[List[Relation], Dict[Tuple[str, Tuple[Tuple[str, str], ...]], int]]:
        """Generate candidates for Next State Prediction (Positives + Sampled Negatives).
        
        Args:
            s: State graph (Ground Truth for next state)
            name2idx: Object name to index mapping
            max_negatives: Hard cap on negative samples
            neg_ratio: Ratio of negatives to positives (e.g. 1.0 = balanced)
            
        Returns:
            candidates: List of Relation objects (Positives + Negatives)
            labels: Dict mapping (pred, params) -> 1 (Positive) or 0 (Negative)
        """
        # 1. Identify positives (unique) and schemas
        positive_keys = set()
        pred_to_schema_pos: Dict[str, Dict[Tuple[str, ...], List[Relation]]] = {}
        for r in s.relations:
            key = (r.pred, tuple(r.params))
            if key in positive_keys:
                continue
            positive_keys.add(key)
            arg_types = tuple(t for t, _ in r.params)
            pred_to_schema_pos.setdefault(r.pred, {}).setdefault(arg_types, []).append(r)

        if not pred_to_schema_pos:
            return [], {}

        # 2. Build object pool
        objects_by_type: Dict[str, List[str]] = {}
        for (t, name) in name2idx.keys():
            objects_by_type.setdefault(t, []).append(name)

        # 3. Filter schemas: skip saturated predicates where negatives are impossible
        pred_to_arg_types: Dict[str, List[Tuple[Tuple[str, ...], List[List[str]]]]] = {}
        for pred, schema_map in pred_to_schema_pos.items():
            valid_schemas: List[Tuple[Tuple[str, ...], List[List[str]]]] = []
            for arg_types, rels in schema_map.items():
                pools: List[List[str]] = []
                total_possible = 1
                valid = True
                for t in arg_types:
                    pool = objects_by_type.get(t)
                    if not pool:
                        valid = False
                        break
                    pools.append(pool)
                    total_possible *= len(pool)
                if not valid:
                    continue
                if len(rels) >= total_possible:
                    continue
                valid_schemas.append((arg_types, pools))
            if valid_schemas:
                pred_to_arg_types[pred] = valid_schemas

        if not pred_to_arg_types:
            return [], {}

        # 4. Keep positives only for unsaturated schemas
        labels: Dict[Tuple[str, Tuple[Tuple[str, str], ...]], int] = {}
        positives: List[Relation] = []
        pred_to_pos: Dict[str, List[Relation]] = {}
        for pred, schema_map in pred_to_schema_pos.items():
            valid_schema_set = {schema for schema, _ in pred_to_arg_types.get(pred, [])}
            if not valid_schema_set:
                continue
            for arg_types, rels in schema_map.items():
                if arg_types not in valid_schema_set:
                    continue
                for r in rels:
                    key = (r.pred, tuple(r.params))
                    positives.append(r)
                    labels[key] = 1
                    pred_to_pos.setdefault(pred, []).append(r)

        if not positives:
            return [], {}

        # 5. Sample negatives with per-predicate balancing and hard negatives
        negatives: List[Relation] = []
        existing_keys = set(labels.keys())
        if neg_ratio is None:
            neg_ratio = 1.0

        min_neg_per_pred = 1
        max_corrupt_per_pos = 2

        for pred, pos_list in pred_to_pos.items():
            if not pos_list:
                continue
            target_neg = int(len(pos_list) * neg_ratio)
            target_neg = max(min_neg_per_pred, target_neg)
            negs_for_pred = 0

            # Hard negatives by corruption of positives
            for r in pos_list:
                if negs_for_pred >= target_neg:
                    break
                if not r.params:
                    continue
                for _ in range(max_corrupt_per_pos):
                    if negs_for_pred >= target_neg:
                        break
                    arg_idx = self.rng.randrange(len(r.params))
                    arg_type, arg_name = r.params[arg_idx]
                    pool = objects_by_type.get(arg_type, [])
                    if len(pool) <= 1:
                        continue
                    replacement = None
                    for _ in range(5):
                        cand = self.rng.choice(pool)
                        if cand != arg_name:
                            replacement = cand
                            break
                    if replacement is None:
                        continue
                    new_params = list(r.params)
                    new_params[arg_idx] = (arg_type, replacement)
                    key = (pred, tuple(new_params))
                    if key in existing_keys:
                        continue
                    existing_keys.add(key)
                    labels[key] = 0
                    negatives.append(Relation(pred=pred, params=new_params))
                    negs_for_pred += 1

            # Fill remaining with random negatives
            attempts = 0
            max_attempts = max(10, target_neg * 10)
            valid_schemas = pred_to_arg_types.get(pred, [])
            while negs_for_pred < target_neg and attempts < max_attempts:
                attempts += 1
                arg_types, pools = self.rng.choice(valid_schemas)
                params = []
                for t, pool in zip(arg_types, pools):
                    obj = self.rng.choice(pool)
                    params.append((t, obj))
                key = (pred, tuple(params))
                if key in existing_keys:
                    continue
                existing_keys.add(key)
                labels[key] = 0
                negatives.append(Relation(pred=pred, params=params))
                negs_for_pred += 1

        if max_negatives is not None and len(negatives) > max_negatives:
            self.rng.shuffle(negatives)
            negatives = negatives[:max_negatives]
            keep_neg_keys = {(r.pred, tuple(r.params)) for r in negatives}
            labels = {k: v for k, v in labels.items() if v == 1 or k in keep_neg_keys}

        candidates = positives + negatives
        self.rng.shuffle(candidates)
        return candidates, labels

    def build_state(
        self, 
        s: StateGraph, 
        s_next: Optional[StateGraph] = None,
        goal_graph: StateGraph = None,
        domain_name: Optional[str] = None,
    ) -> HeteroData:
        """Build HeteroData for a single state (for Task E / MTM / NSP).
        
        Args:
            s: Current state graph (provides objects and _s relations)
            s_next: Next state graph (provides Ground Truth for NSP candidates)
            goal_graph: Optional goal state for conditioning
            domain_name: Optional domain name for rich text generation
        
        Returns:
            HeteroData with:
            - Object nodes (from s + s_next)
            - Relation nodes (_s suffix) representing s structure
            - Candidate relation nodes (_cand suffix) for NSP (if s_next provided)
        """
        data = HeteroData()
        
        # Objects: merge s and s_next to ensure coverage for candidates
        if s_next:
            by_type = merge_objects(s, s_next)
        else:
            by_type = s.objects.by_type
            
        name2idx = self._add_objects(data, by_type)
        
        # Always add actual relations of current state (context)
        self._add_relations(data, s.relations, name2idx, suffix="s")
        
        # If next state provided, generate NSP candidates (Positives + Negatives)
        # These represent "What might exist in next step?"
        # They are added to THIS graph so their embeddings come from S_t context.
        if s_next:
            candidates, labels = self._generate_nsp_candidates(
                s_next, 
                name2idx,
                neg_ratio=self.neg_sample_ratio
            )
            
            # Add candidate relations with y_exist labels
            self._add_relations(
                data, candidates, name2idx, suffix="cand",
                add_label_name="y_exist", add_labels=labels
            )
        
        # Global node
        self._ensure_node_store(data, "global")
        data["global"].x = torch.zeros((1, 1), dtype=torch.float32)
        data["global"].name.append("<global>")
        
        # Goal node (if provided)
        if goal_graph is not None:
            goal_text = self._goal_to_text(goal_graph)
            self._ensure_node_store(data, "goal")
            data["goal"].x = torch.zeros((1, 1), dtype=torch.float32)
            data["goal"].name.append("<goal>")
            data["goal"].text = [goal_text]
        
        # NOTE: Rich text enrichment DISABLED for cache-only mode
        # Node semantic = type_embedding (from cache) + id_embedding (learnable)
        # Relation semantic = schema_text (from cache), e.g., "at(person,city)"
        # Dynamic rich text cannot be pre-cached, so we use simple type/schema names
        
        return data

    def build(self, s: StateGraph, sp: StateGraph, action_name: str, goal_graph: StateGraph, goal_distance: int, domain_name: Optional[str] = None) -> HeteroData:
        """Build HeteroData graph from a transition.
        
        Args:
            s: Current state graph
            sp: Next state graph (s')
            action_name: Name of the action taken
            goal_graph: Goal state graph
            goal_distance: Number of steps to reach goal from s
        
        Returns:
            HeteroData with all node/edge features and task labels
            
        Note:
            Task C candidates use negative sampling to prevent information leakage.
            The _cand nodes contain:
            - Positive samples: relations truly added in s' (y_add=1)
            - Negative samples: random relations not in s or s' (y_add=0)
        """
        adds, dels = diff_relations(s, sp)
        
        # Label dicts for Task C deletions (on s relations)
        del_labels: Dict[Tuple[str, Tuple[Tuple[str, str], ...]], int] = {
            (r.pred, tuple(r.params)): 1 for r in dels
        }
        
        data = HeteroData()
        
        # Objects: union of s and sp (needed for negative sampling)
        by_type = merge_objects(s, sp)
        name2idx = self._add_objects(data, by_type)
        
        # Relations from s (Task C: deletions)
        self._add_relations(data, s.relations, name2idx, suffix="s",
                           add_label_name="y_del", add_labels=del_labels)
        
        # Task C additions: use negative sampling instead of exposing sp directly
        # Positive samples: truly added relations
        # Negative samples: random relations not in s or sp
        num_positives = len(adds)
        num_negatives = max(int(num_positives * self.neg_sample_ratio), num_positives)
        
        negatives = self._generate_negative_samples(s, sp, adds, name2idx, num_negatives)
        
        # Combine positives and negatives, shuffle to prevent position bias
        cand_relations = adds + negatives
        self.rng.shuffle(cand_relations)
        
        # Only true additions have y_add=1
        add_labels: Dict[Tuple[str, Tuple[Tuple[str, str], ...]], int] = {
            (r.pred, tuple(r.params)): 1 for r in adds
        }
        
        self._add_relations(data, cand_relations, name2idx, suffix="cand",
                           add_label_name="y_add", add_labels=add_labels)
        
        # Global node
        self._ensure_node_store(data, "global")
        data["global"].x = torch.zeros((1, 1), dtype=torch.float32)
        data["global"].name.append("<global>")
        data["global"].y_action_name = action_name
        
        # Goal node (Task D)
        goal_text = self._goal_to_text(goal_graph)
        self._ensure_node_store(data, "goal")
        data["goal"].x = torch.zeros((1, 1), dtype=torch.float32)
        data["goal"].name.append("<goal>")
        data["goal"].text = [goal_text]
        data["goal"].distance = torch.tensor([goal_distance], dtype=torch.long)
        
        # Enrich with rich semantic text if domain schema available
        if domain_name:
            # NOTE: Rich text enrichment DISABLED for cache-only mode
            pass
        
        return data
    
    def _generate_all_candidates(
        self,
        s: StateGraph,
        name2idx: Dict[Tuple[str, str], int],
    ) -> List[Relation]:
        """Generate ALL possible candidate relations (for inference).
        
        Enumerates all type-compatible combinations for each predicate,
        excluding relations that already exist in s.
        
        Args:
            s: Current state
            name2idx: Object name to index mapping
        
        Returns:
            List of all candidate Relation objects
        """
        from itertools import product
        
        # 1. Extract existing relation keys
        existing_keys: set = set()
        for r in s.relations:
            existing_keys.add((r.pred, tuple(r.params)))
        
        # 2. Extract predicate schemas
        pred_schemas: Dict[str, set] = {}
        for r in s.relations:
            arg_types = tuple(t for t, _ in r.params)
            pred_schemas.setdefault(r.pred, set()).add(arg_types)
        
        if not pred_schemas:
            return []
        
        # 3. Build object pool by type
        objects_by_type: Dict[str, List[str]] = {}
        for (t, name) in name2idx.keys():
            objects_by_type.setdefault(t, []).append(name)
        
        # 4. Enumerate all combinations
        candidates: List[Relation] = []
        for pred, schema_set in pred_schemas.items():
            for arg_types in schema_set:
                # Check if all types have objects
                type_objs = []
                valid = True
                for t in arg_types:
                    if t not in objects_by_type or not objects_by_type[t]:
                        valid = False
                        break
                    type_objs.append([(t, obj) for obj in objects_by_type[t]])
                
                if not valid:
                    continue
                
                # Enumerate all combinations
                for combo in product(*type_objs):
                    params = list(combo)
                    key = (pred, tuple(params))
                    if key not in existing_keys:
                        candidates.append(Relation(pred=pred, params=params))
        
        return candidates

    def get_candidate_statistics(
        self,
        s: StateGraph,
        s_next: Optional[StateGraph] = None,
    ) -> Dict[str, int]:
        """Return candidate-count statistics for training vs inference.

        Args:
            s: Current state graph.
            s_next: Optional next-state graph. When omitted, ``s`` is used as the
                positive source for the training-style NSP candidate builder.

        Returns:
            Dict with:
            - num_positive
            - num_negative
            - num_train_candidates
            - num_infer_candidates
            - object_count
        """
        train_target = s_next if s_next is not None else s
        by_type = merge_objects(s, train_target) if s_next is not None else s.objects.by_type
        name2idx = {(t, name): idx for idx, (t, name) in enumerate(
            (item for t in sorted(by_type.keys()) for item in [(t, obj) for obj in sorted(by_type[t])])
        )}

        train_candidates, train_labels = self._generate_nsp_candidates(
            train_target,
            name2idx,
            neg_ratio=self.neg_sample_ratio,
        )
        infer_candidates = self._generate_all_candidates(s, name2idx)
        num_positive = sum(1 for value in train_labels.values() if value == 1)
        num_negative = sum(1 for value in train_labels.values() if value == 0)
        object_count = sum(len(items) for items in by_type.values())
        return {
            "num_positive": num_positive,
            "num_negative": num_negative,
            "num_train_candidates": len(train_candidates),
            "num_infer_candidates": len(infer_candidates),
            "object_count": object_count,
        }
    
    def build_for_inference(
        self,
        s: StateGraph,
        goal_graph: StateGraph,
    ) -> HeteroData:
        """Build HeteroData graph for inference (no s' available).
        
        Generates ALL possible candidate relations for prediction.
        Used at inference time when we don't know the next state.
        
        Args:
            s: Current state graph
            goal_graph: Goal state graph
        
        Returns:
            HeteroData with _cand containing ALL possible candidates
        """
        data = HeteroData()
        
        # Objects from s only
        by_type = s.objects.by_type
        name2idx = self._add_objects(data, by_type)
        
        # Relations from s (no deletion labels needed for inference)
        self._add_relations(data, s.relations, name2idx, suffix="s")
        
        # ALL possible candidates (for inference)
        all_candidates = self._generate_all_candidates(s, name2idx)
        self._add_relations(data, all_candidates, name2idx, suffix="cand")
        
        # Global node (no action label for inference)
        self._ensure_node_store(data, "global")
        data["global"].x = torch.zeros((1, 1), dtype=torch.float32)
        data["global"].name.append("<global>")
        
        # Goal node
        goal_text = self._goal_to_text(goal_graph)
        self._ensure_node_store(data, "goal")
        data["goal"].x = torch.zeros((1, 1), dtype=torch.float32)
        data["goal"].name.append("<goal>")
        data["goal"].text = [goal_text]
        
        return data
    
    def build_from_row(self, row: Dict, state_parser) -> HeteroData:
        """Build graph from a data row using a domain-specific state parser.
        
        Args:
            row: Dict with keys: state_t, state_next, action_name, goal_state, goal_distance
            state_parser: Callable that converts state dict to StateGraph
        
        Returns:
            HeteroData graph
        """
        s = state_parser(row["state_t"])
        sp = state_parser(row["state_next"])
        goal_graph = state_parser(row["goal_state"])
        return self.build(
            s=s,
            sp=sp,
            action_name=str(row.get("action_name", "")),
            goal_graph=goal_graph,
            goal_distance=int(row.get("goal_distance", 0)),
        )
