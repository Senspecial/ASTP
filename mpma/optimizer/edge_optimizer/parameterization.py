#!/usr/bin/env python
# -*- coding: utf-8 -*-

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, List, Tuple, Dict, Optional
import hashlib
import random
import warnings
from collections import defaultdict


class ConnectDistribution(nn.Module):
    def __init__(self, potential_connections):
        super().__init__()
        self.potential_connections = potential_connections


class EdgeWiseDistribution(ConnectDistribution):
    def __init__(self,
                 potential_connections: List[Tuple],
                 decision_operation_id: str,
                 initial_probability: float = 0.5,
                 ):
        super().__init__(potential_connections)
        init_logit = torch.log(torch.tensor(initial_probability / (1 - initial_probability)))
        init_tensor = torch.ones(
            len(potential_connections),
            requires_grad=True) * init_logit
        self.decision_operation_id = decision_operation_id
        self.edge_logits = torch.nn.Parameter(init_tensor)

    def random_sample_num_edges(self, num_edges: int) -> Dict[str, List[str]]:
        edgelist = defaultdict(list)
        if num_edges > len(self.potential_connections):
            for potential_connection in self.potential_connections:
                edgelist[potential_connection[0]].append(potential_connection[1])
        elif num_edges <= 0:
            raise ValueError(
                "sample non edges in function random_sample_num_edges, path:MPMA/mpma/optimizer/edge_optimizer/parameterization.py")
        else:
            sampled_potential_connections = random.sample(self.potential_connections, num_edges)
            for sampled_connection in sampled_potential_connections:
                edgelist[sampled_connection[0]].append(sampled_connection[1])

            while not edgelist[self.decision_operation_id]:
                for potential_connection in self.potential_connections:
                    if potential_connection[0] == self.decision_operation_id:
                        if random.randint(0, 1) > 0.5:
                            edgelist[potential_connection[0]].append(potential_connection[1])

        return edgelist

    def realize_full(self) -> Dict[str, List[str]]:
        edgelist = defaultdict(list)
        for potential_connection in self.potential_connections:
            edgelist[potential_connection[0]].append(potential_connection[1])
        return edgelist

    def realize_chain(self) -> Dict[str, List[str]]:
        random.shuffle(self.potential_connections)
        edgelist = defaultdict(list)
        nodelist = {}
        node = self.decision_operation_id
        nodelist[node] = 1
        while True:
            check = 0
            for potential_connection in self.potential_connections:
                if potential_connection[0] == node and potential_connection[1] not in nodelist:
                    edgelist[potential_connection[0]].append(potential_connection[1])
                    node = potential_connection[1]
                    nodelist[node] = 1
                    check = 1
            if not check:
                break
        return edgelist

    def realize_tree(self) -> Dict[str, List[str]]:
        # consider a tree with root, root->left and root->right
        edgelist = defaultdict(list)
        nodelist = {}
        node = None
        while True:
            random.shuffle(self.potential_connections)
            node = self.potential_connections[0][0]
            if node != self.decision_operation_id:
                break
        edgelist[self.decision_operation_id].append(node)
        nodelist[self.decision_operation_id] = 1
        nodelist[node] = 1
        queue = [node]
        while queue:
            root = queue.pop(0)
            for potential_connection in self.potential_connections:
                if potential_connection[0] == root and potential_connection[1] not in nodelist:
                    edgelist[root].append(potential_connection[1])
                    queue.append(potential_connection[1])
                    nodelist[potential_connection[1]] = 1
                    if len(edgelist[root]) == 2:
                        break
        return edgelist

    def realize_star(self) -> Dict[str, List[str]]:
        edgelist = defaultdict(list)
        center_node = None
        while True:
            random.shuffle(self.potential_connections)
            center_node = self.potential_connections[0][0]
            if center_node != self.decision_operation_id:
                break
        edgelist[self.decision_operation_id].append(center_node)
        for potential_connection in self.potential_connections:
            if potential_connection[0] == center_node and potential_connection[1] != self.decision_operation_id:
                edgelist[center_node].append(potential_connection[1])
        return edgelist

    def realize_cycle(self) -> Dict[str, List[str]]:
        edgelist = defaultdict(list)
        random.shuffle(self.potential_connections)
        nodes = []
        for potential_connection in self.potential_connections:
            if potential_connection[0] not in nodes and potential_connection[0] != self.decision_operation_id:
                nodes.append(potential_connection[0])
        nnodes = len(nodes)
        for i in range(nnodes):
            if i < nnodes - 1:
                edgelist[nodes[i]].append(nodes[i + 1])
            else:
                edgelist[nodes[-1]].append(nodes[0])
        while not edgelist[self.decision_operation_id]:
            for potential_connection in self.potential_connections:
                if potential_connection[0] == self.decision_operation_id:
                    if random.randint(0, 1) > 0.5:
                        edgelist[potential_connection[0]].append(potential_connection[1])
        return edgelist

    def realize_bicycle(self) -> Dict[str, List[str]]:
        edgelist = defaultdict(list)
        random.shuffle(self.potential_connections)
        nodes = []
        for potential_connection in self.potential_connections:
            if potential_connection[0] not in nodes and potential_connection[0] != self.decision_operation_id:
                nodes.append(potential_connection[0])
        nnodes = len(nodes)
        for i in range(nnodes):
            if i < nnodes - 1:
                edgelist[nodes[i]].append(nodes[i + 1])
                edgelist[nodes[i + 1]].append(nodes[i])
            else:
                edgelist[nodes[0]].append(nodes[-1])
                edgelist[nodes[-1]].append(nodes[0])

        while not edgelist[self.decision_operation_id]:
            for potential_connection in self.potential_connections:
                if potential_connection[0] == self.decision_operation_id:
                    if random.randint(0, 1) > 0.5:
                        edgelist[potential_connection[0]].append(potential_connection[1])
        return edgelist

    def realize_mask(self, edge_mask: torch.Tensor) -> Dict[str, List[str]]:
        edgelist = defaultdict(list)
        for potential_connection, is_edge in zip(self.potential_connections, edge_mask):
            if is_edge:
                edgelist[potential_connection[0]].append(potential_connection[1])

        while not edgelist[self.decision_operation_id]:
            for potential_connection in self.potential_connections:
                if potential_connection[0] == self.decision_operation_id:
                    if random.randint(0, 1) > 0.5:
                        edgelist[potential_connection[0]].append(potential_connection[1])
        return edgelist

    def realize(self,
                temperature: float = 1.0,  # must be >= 1.0
                query_text: Optional[str] = None,
                ) -> Tuple[Dict[str, List[str]], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        log_probs = []
        edgelist = defaultdict(list)

        id2index = {}
        count = 0
        for node1, node2 in self.potential_connections:
            if node1 not in id2index:
                id2index[node1] = count
                count = count + 1
        
        degrees = torch.tensor([0.0 for i in range(len(id2index))])
        probs = []

        for potential_connection, edge_logit in zip(self.potential_connections, self.edge_logits):
            if potential_connection[0] != self.decision_operation_id:
                edge_prob = torch.sigmoid(edge_logit / temperature)
                degrees[id2index[potential_connection[0]]] = degrees[id2index[potential_connection[0]]] + edge_prob
                probs.append(edge_prob)
                if torch.rand(1) < edge_prob:
                    edgelist[potential_connection[0]].append(potential_connection[1])
                    log_probs.append(torch.log(edge_prob))
                else:
                    log_probs.append(torch.log(1 - edge_prob))

        decision_log_probs = []
        while not edgelist[self.decision_operation_id]:
            for potential_connection, edge_logit in zip(self.potential_connections, self.edge_logits):
                if potential_connection[0] == self.decision_operation_id:
                    edge_prob = torch.sigmoid(edge_logit / temperature)
                    degrees[id2index[potential_connection[0]]] = degrees[id2index[potential_connection[0]]] + edge_prob
                    probs.append(edge_prob)
                    if torch.rand(1) < edge_prob:
                        edgelist[potential_connection[0]].append(potential_connection[1])
                        decision_log_probs.append(torch.log(edge_prob))
                    else:
                        decision_log_probs.append(torch.log(1 - edge_prob))
        
        probs = torch.stack(probs)
        sparse = torch.norm(probs, p=2) ** 2

        balance = torch.var(degrees, unbiased=True)

        log_probs.extend(decision_log_probs)
        log_prob = torch.sum(torch.stack(log_probs))
        # Bernoulli entropy over edge probabilities. ``probs`` was already
        # stacked into a 1D tensor a few lines above (it is reused for
        # the sparse-loss L2 norm), so we operate on it directly.
        entropy = -(
            probs * torch.log(probs + 1e-8)
            + (1 - probs) * torch.log(1 - probs + 1e-8)
        ).sum()
        return edgelist, log_prob, sparse, balance, entropy


class SATADistribution(ConnectDistribution):
    """
    Sparse Activation Topology Architecture (SATA) Distribution.

    MoE-inspired dynamic topology routing for multi-agent systems:
    - Semantic similarity routing via learnable agent embeddings
    - Top-K sparse edge activation (from broadcast to on-demand connectivity)
    - Expert sub-graph restructuring with pool-aware routing
    - Load balancing and backup path retention for robust routing
    """

    DEFAULT_POOLS = {
        'mmlu': {
            'math_quantitative': ['Mathematician', 'Economist', 'Programmer'],
            'humanities': ['Historian', 'Lawyer', 'Critic'],
            'science_health': ['Doctor', 'Psychologist'],
            'general': ['KnowledgeableExpert'],
        },
        'gsm8k': {
            'math': ['MathSolver', 'MathematicalAnalyst', 'MathProgrammingExpert'],
            'verification': ['Inspector'],
        },
        'humaneval': {
            'design': ['AlgorithmDesigner', 'ProjectManager'],
            'implementation': ['ProgrammingExpert', 'BugFixer'],
            'testing': ['TestAnalyst'],
        },
        'aqua': {
            'math': ['MathSolver', 'MathematicalAnalyst', 'MathProgrammingExpert'],
            'verification': ['Inspector'],
        },
        'svamp': {
            'math': ['MathSolver', 'MathematicalAnalyst', 'MathProgrammingExpert'],
            'verification': ['Inspector'],
        },
        'multiarith': {
            'math': ['MathSolver', 'MathematicalAnalyst', 'MathProgrammingExpert'],
            'verification': ['Inspector'],
        },
        'math': {
            'math': ['MathSolver', 'MathematicalAnalyst', 'MathProgrammingExpert'],
            'verification': ['Inspector'],
        },
    }

    def __init__(
        self,
        potential_connections: List[Tuple],
        decision_operation_id: str,
        agent_id_to_role: Dict[str, str],
        embedding_dim: int = 64,
        top_k: Optional[int] = None,
        n_backup: int = 2,
        per_receiver_k: int = 2,
        expert_pools: Optional[Dict[str, List[str]]] = None,
        pool_bonus: float = 0.5,
        initial_probability: float = 0.2,
        use_text_embeddings: bool = False,
        domain: str = 'mmlu',
        bias_step: float = 0.01,
    ):
        super().__init__(potential_connections)

        self.decision_operation_id = decision_operation_id
        self.agent_id_to_role = agent_id_to_role
        self.embedding_dim = embedding_dim
        self.n_backup = n_backup
        self.pool_bonus = pool_bonus
        self.domain = domain
        # When > 0, each non-decision receiver picks its own Top-k incoming
        # senders (MoE-token-style, every agent guaranteed >=1 in-edge).
        # When 0, fall back to legacy global Top-K over all non-decision edges.
        self.per_receiver_k = max(0, int(per_receiver_k))

        agent_id_set = set()
        for c in potential_connections:
            agent_id_set.add(c[0])
            agent_id_set.add(c[1])
        self.agent_ids = sorted(list(agent_id_set))
        self.agent_id_to_idx = {aid: i for i, aid in enumerate(self.agent_ids)}
        n_agents = len(self.agent_ids)

        n_non_decision = sum(
            1 for c in potential_connections if c[0] != decision_operation_id
        )
        if top_k is None:
            self.top_k = min(n_agents * 2, max(n_non_decision, 1))
        else:
            self.top_k = min(top_k, max(n_non_decision, 1))

        self.agent_embeddings = nn.Parameter(
            torch.randn(n_agents, embedding_dim) * 0.1
        )
        self.default_query_embed = nn.Parameter(torch.randn(embedding_dim) * 0.1)
        # Small MLP head for the state-aware edge term.  Replaces the previous
        # 5 weighted dot products (src_state·q, dst_state·q, src·dst,
        # src_state·dst_embed, dst_state·src_embed), which had no non-linearity
        # and capped the state-aware contribution at O(0.1/√d) per term so it
        # could not steer routing within a 30-50 iter REINFORCE budget.
        #
        # Architecture:
        #   LayerNorm(5*d, affine=False)  → standardise heterogeneous inputs
        #   Linear(5*d → d), GELU
        #   Linear(d → 1)                  per-edge scalar contribution
        #
        # ``elementwise_affine=False`` keeps LayerNorm parameter-free so the
        # state-head Parameter set is exactly {lin1.weight, lin1.bias,
        # lin2.weight, lin2.bias}.  At forward time we clone each of these
        # exactly like ``agent_embeddings`` to stay safe under cross-batch
        # pipelining (optimizer.step() between launch and backward bumps
        # version counters; CloneBackward decouples the saved-for-backward
        # tensor from the live Parameter).
        state_hidden = embedding_dim
        self.state_ln = nn.LayerNorm(
            5 * embedding_dim, elementwise_affine=False
        )
        self.state_lin1 = nn.Linear(5 * embedding_dim, state_hidden)
        self.state_lin2 = nn.Linear(state_hidden, 1)
        with torch.no_grad():
            self.state_lin2.bias.zero_()

        # Real sparse-prior init: edge_bias logit corresponds to
        # initial_probability directly (the previous `* 0.1` collapsed the
        # prior to ~0.5 regardless of the requested probability, so the
        # router could not distinguish "open" vs "closed" before training
        # produced any signal and the first ~5 steps were effectively
        # random topology).  Default initial_probability=0.2 gives a
        # sparse-leaning prior so REINFORCE has a meaningful starting
        # point on the very first batch.
        init_logit_val = math.log(initial_probability / (1.0 - initial_probability))
        self.edge_bias = nn.Parameter(
            torch.full((len(potential_connections),), init_logit_val)
        )

        # IMPORTANT: ``potential_connections`` from system.py uses the
        # receiver-centric convention ``(receiver_id, sender_id)`` — see
        # ``aggregate()`` where ``edgelist[receiver]`` lists its senders.
        # We deliberately register ``src_indices`` as the **sender** index
        # and ``dst_indices`` as the **receiver** index, matching the
        # standard "edge src→dst" graph-theory convention.  This keeps
        # downstream code (load balancing on receivers, per-receiver Top-K
        # on dst, etc.) semantically correct.
        src_idx_list = [self.agent_id_to_idx[c[1]] for c in potential_connections]
        dst_idx_list = [self.agent_id_to_idx[c[0]] for c in potential_connections]
        self.register_buffer(
            'src_indices', torch.tensor(src_idx_list, dtype=torch.long)
        )
        self.register_buffer(
            'dst_indices', torch.tensor(dst_idx_list, dtype=torch.long)
        )

        dec_mask = torch.tensor([
            1.0 if c[0] == decision_operation_id else 0.0
            for c in potential_connections
        ])
        self.register_buffer('decision_mask', dec_mask)

        if expert_pools is not None:
            self._setup_pools_from_dict(expert_pools)
        elif domain in self.DEFAULT_POOLS:
            self._setup_pools_from_roles(self.DEFAULT_POOLS[domain])
        else:
            self.register_buffer(
                'pool_mask', torch.zeros(len(potential_connections))
            )

        self.use_text_embeddings = use_text_embeddings
        self._text_encoder = None
        if use_text_embeddings:
            self._init_text_encoder()

        self.register_buffer('agent_load_ema', torch.zeros(n_agents))
        self.load_momentum = 0.9

        self.register_buffer('routing_bias', torch.zeros(n_agents))
        self.bias_step = bias_step

    def _init_text_encoder(self):
        try:
            from sentence_transformers import SentenceTransformer
            self._text_encoder = SentenceTransformer('all-MiniLM-L6-v2')
            # ``get_embedding_dimension`` is the new name in sentence-transformers
            # >= 3.x; fall back to the deprecated ``get_sentence_embedding_dimension``
            # for older versions to keep the code portable.
            get_dim = getattr(
                self._text_encoder,
                'get_embedding_dimension',
                None,
            ) or self._text_encoder.get_sentence_embedding_dimension
            text_dim = get_dim()
            self.text_projection = nn.Linear(text_dim, self.embedding_dim)
        except ImportError:
            warnings.warn(
                "sentence-transformers not installed, falling back to learned "
                "embeddings. Install with: pip install sentence-transformers"
            )
            self.use_text_embeddings = False

    def _setup_pools_from_dict(self, pool_dict: Dict[str, List[str]]):
        agent_pool = {}
        for pool_name, aids in pool_dict.items():
            for aid in aids:
                agent_pool[aid] = pool_name
        mask = torch.zeros(len(self.potential_connections))
        for i, (src, dst) in enumerate(self.potential_connections):
            if src in agent_pool and dst in agent_pool:
                if agent_pool[src] == agent_pool[dst]:
                    mask[i] = 1.0
        self.register_buffer('pool_mask', mask)

    def _setup_pools_from_roles(self, role_pools: Dict[str, List[str]]):
        role_to_pool = {}
        for pool_name, roles in role_pools.items():
            for role in roles:
                role_to_pool[role] = pool_name
        mask = torch.zeros(len(self.potential_connections))
        for i, (src, dst) in enumerate(self.potential_connections):
            src_role = self.agent_id_to_role.get(src, '')
            dst_role = self.agent_id_to_role.get(dst, '')
            src_pool = role_to_pool.get(src_role)
            dst_pool = role_to_pool.get(dst_role)
            if src_pool and dst_pool and src_pool == dst_pool:
                mask[i] = 1.0
        self.register_buffer('pool_mask', mask)

    # ------------------------------------------------------------------
    # Emergent pool discovery from learned embeddings
    # ------------------------------------------------------------------

    def discover_pools(self, n_clusters: Optional[int] = None, method: str = 'kmeans') -> Dict[str, List[str]]:
        """Cluster agent_embeddings to discover emergent expert pools.

        Args:
            n_clusters: Number of clusters. None = auto-select via silhouette score.
            method: 'kmeans' or 'spectral'.

        Returns:
            Dict mapping discovered pool name -> list of agent roles.
        """
        from sklearn.cluster import KMeans, SpectralClustering
        from sklearn.metrics import silhouette_score

        with torch.no_grad():
            embeds = self.agent_embeddings.detach().cpu().numpy()

        non_decision_ids = [
            aid for aid in self.agent_ids if aid != self.decision_operation_id
        ]
        non_decision_idx = [self.agent_id_to_idx[aid] for aid in non_decision_ids]
        X = embeds[non_decision_idx]

        if len(X) <= 2:
            return {'pool_0': [self.agent_id_to_role.get(aid, aid) for aid in non_decision_ids]}

        if n_clusters is None:
            best_k, best_score = 2, -1.0
            for k in range(2, min(len(X), 6)):
                km = KMeans(n_clusters=k, n_init=10, random_state=42)
                labels = km.fit_predict(X)
                score = silhouette_score(X, labels) if len(set(labels)) > 1 else -1
                if score > best_score:
                    best_score = score
                    best_k = k
            n_clusters = best_k

        if method == 'spectral' and len(X) > n_clusters:
            clusterer = SpectralClustering(n_clusters=n_clusters, random_state=42, affinity='rbf')
        else:
            clusterer = KMeans(n_clusters=n_clusters, n_init=10, random_state=42)

        labels = clusterer.fit_predict(X)

        pools: Dict[str, List[str]] = {}
        for aid, label in zip(non_decision_ids, labels):
            pool_name = f"discovered_{label}"
            role = self.agent_id_to_role.get(aid, aid)
            pools.setdefault(pool_name, []).append(role)

        return pools

    def compare_pools(self, n_clusters: Optional[int] = None) -> Dict[str, Any]:
        """Compare hardcoded DEFAULT_POOLS with auto-discovered pools.

        Returns a dict with:
          - 'hardcoded': the original pool assignments
          - 'discovered': the clustering result
          - 'agreement': fraction of agent-pairs where same-pool status matches
          - 'similarity_matrix': pairwise cosine similarity of agent embeddings
        """
        import numpy as np

        discovered = self.discover_pools(n_clusters)

        hardcoded = self.DEFAULT_POOLS.get(self.domain, {})

        non_decision_ids = [
            aid for aid in self.agent_ids if aid != self.decision_operation_id
        ]
        roles = [self.agent_id_to_role.get(aid, aid) for aid in non_decision_ids]

        def role_to_pool_map(pool_dict):
            mapping = {}
            for pool_name, pool_roles in pool_dict.items():
                for r in pool_roles:
                    mapping[r] = pool_name
            return mapping

        hard_map = role_to_pool_map(hardcoded)
        disc_map = role_to_pool_map(discovered)

        agree, total = 0, 0
        for i, r1 in enumerate(roles):
            for j, r2 in enumerate(roles):
                if i >= j:
                    continue
                hard_same = hard_map.get(r1) == hard_map.get(r2) and hard_map.get(r1) is not None
                disc_same = disc_map.get(r1) == disc_map.get(r2) and disc_map.get(r1) is not None
                if hard_same == disc_same:
                    agree += 1
                total += 1

        with torch.no_grad():
            embeds = self.agent_embeddings.detach().cpu()
            idx = [self.agent_id_to_idx[aid] for aid in non_decision_ids]
            E = embeds[idx]
            norms = E.norm(dim=1, keepdim=True).clamp(min=1e-8)
            sim = (E @ E.T) / (norms @ norms.T)
            sim_np = sim.numpy()

        return {
            'hardcoded': hardcoded,
            'discovered': discovered,
            'agreement': agree / total if total > 0 else 1.0,
            'roles': roles,
            'similarity_matrix': sim_np,
        }

    def update_pools_from_embeddings(self, n_clusters: Optional[int] = None):
        """Replace pool_mask with auto-discovered clusters (call after training)."""
        discovered = self.discover_pools(n_clusters)

        role_to_pool = {}
        for pool_name, pool_roles in discovered.items():
            for r in pool_roles:
                role_to_pool[r] = pool_name

        mask = torch.zeros(len(self.potential_connections))
        for i, (src, dst) in enumerate(self.potential_connections):
            src_role = self.agent_id_to_role.get(src, '')
            dst_role = self.agent_id_to_role.get(dst, '')
            src_pool = role_to_pool.get(src_role)
            dst_pool = role_to_pool.get(dst_role)
            if src_pool and dst_pool and src_pool == dst_pool:
                mask[i] = 1.0

        self.pool_mask.copy_(mask)
        return discovered

    def _message_to_text(self, messages: Optional[List[Any]]) -> str:
        if not messages:
            return ""
        # Concatenate the last up-to-2 non-EOF messages instead of only the
        # first one.  Agents with multi-op outputs or aggregator outputs were
        # previously truncated to messages[0], losing most of the signal.
        texts: List[str] = []
        for m in messages:
            if bool(getattr(m, 'EOF', False)):
                continue
            t = str(getattr(m, 'textual_output', '') or '')
            if t:
                texts.append(t)
        return " ".join(texts[-2:])

    def _hash_text_embedding(self, text: str) -> torch.Tensor:
        vec = torch.zeros(
            self.embedding_dim,
            device=self.agent_embeddings.device,
            dtype=self.agent_embeddings.dtype,
        )
        for token in text.lower().split():
            digest = hashlib.blake2b(token.encode('utf-8'), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], 'little') % self.embedding_dim
            sign = 1.0 if digest[4] & 1 else -1.0
            vec[idx] += sign
        norm = torch.norm(vec, p=2)
        if norm > 0:
            vec = vec / norm
        return vec

    def _encode_agent_states(
        self,
        agent_messages: Optional[Dict[str, List[Any]]] = None,
    ) -> Optional[torch.Tensor]:
        if agent_messages is None:
            return None

        state_embeds = []
        for agent_id in self.agent_ids:
            text = self._message_to_text(agent_messages.get(agent_id))
            if (
                text
                and self.use_text_embeddings
                and self._text_encoder is not None
            ):
                with torch.no_grad():
                    raw = self._text_encoder.encode(
                        text, convert_to_tensor=True
                    )
                # sentence-transformers internally uses torch.inference_mode(),
                # which produces "inference tensors" that cannot participate in
                # autograd even after a learnable Linear is applied.  Cloning
                # demotes them to regular tensors so text_projection's grads
                # flow correctly.
                raw = raw.detach().clone().float()
                emb = self.text_projection(raw).to(
                    device=self.agent_embeddings.device,
                    dtype=self.agent_embeddings.dtype,
                )
            elif text:
                emb = self._hash_text_embedding(text)
            else:
                emb = torch.zeros(
                    self.embedding_dim,
                    device=self.agent_embeddings.device,
                    dtype=self.agent_embeddings.dtype,
                )
            state_embeds.append(emb)

        return torch.stack(state_embeds, dim=0)

    def _encode_query(
        self,
        query_text: Optional[str] = None,
    ) -> torch.Tensor:
        if (
            query_text
            and self.use_text_embeddings
            and self._text_encoder is not None
        ):
            with torch.no_grad():
                raw = self._text_encoder.encode(
                    query_text, convert_to_tensor=True
                )
            # Clone to demote the inference-mode tensor produced by
            # sentence-transformers (else autograd raises "Inference
            # tensors cannot be saved for backward").
            raw = raw.detach().clone().float()
            return self.text_projection(raw)

        return self.default_query_embed

    def _compute_edge_scores(
        self,
        query_embed: torch.Tensor,
        agent_state_embeds: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute decoupled routing and gating scores for each edge.

        Args:
            query_embed: Query embedding vector.
            agent_state_embeds: Optional current-round thought embeddings with
                shape [num_agents, embedding_dim].  When provided, edge scores
                become state-aware and can change after agents generate their
                current thoughts.

        Returns:
            routing_scores: used for Top-K selection (includes dynamic bias).
            gating_scores:  used for edge weight computation (no dynamic bias).

        Convention: ``src_indices`` indexes the sender of each edge,
        ``dst_indices`` the receiver (set in ``__init__``).  Hence
        ``routing_bias[dst_indices]`` applies the DeepSeek-V3 style
        receiver-side load-balancing bias to each edge.
        """
        # Clone all learnable parameters before they enter the autograd
        # graph. Required for cross-batch pipelining
        # (--pipeline_depth >= 2): when batch N+1's realize() is launched
        # while batch N is still in flight, optimizer.step() between them
        # mutates parameters in-place via ``p.data.addcdiv_(...)`` etc.,
        # which bumps the version counter. Any AsStrided/index view of
        # those parameters that batch N saved for backward would then fail
        # the version check ("expected version 0 instead").
        #
        # CloneBackward does not save the input tensor's value, so the
        # gradient still flows back to the live Parameter — clones are
        # purely a graph-decoupling trick. Cost is trivial: the SATA
        # parameter set is only a few hundred floats total.
        agent_embeddings = self.agent_embeddings.clone()
        edge_bias = self.edge_bias.clone()

        src_embeds = agent_embeddings[self.src_indices]
        dst_embeds = agent_embeddings[self.dst_indices]

        query_embed = query_embed.to(
            device=src_embeds.device,
            dtype=src_embeds.dtype,
        )
        # default_query_embed (Parameter) may have been passed straight
        # through from _encode_query when no text query is supplied;
        # clone defensively here too.
        if query_embed is self.default_query_embed:
            query_embed = query_embed.clone()
        # 1/sqrt(d) scaled dot-product (Transformer/MoE convention). Without
        # this, the sum of 5+ unscaled inner products easily reaches O(10),
        # sigmoid saturates, and gradients vanish on most edges.  Explicit
        # logit biases (edge_bias, pool_bonus, routing_bias) are NOT scaled
        # so they remain meaningful in log-odds space.
        scale = 1.0 / math.sqrt(self.embedding_dim)
        query_src = torch.mv(src_embeds, query_embed) * scale
        query_dst = torch.mv(dst_embeds, query_embed) * scale
        synergy = (src_embeds * dst_embeds).sum(dim=1) * scale

        gating_scores = query_src + query_dst + synergy + edge_bias

        if agent_state_embeds is not None:
            agent_state_embeds = agent_state_embeds.to(
                device=src_embeds.device,
                dtype=src_embeds.dtype,
            )
            # Same graph-decoupling clone as for agent_embeddings: the
            # incoming tensor is derived from text_projection (a Linear
            # with learnable Parameters), so views of it are subject to
            # the same in-place-mutation version check after
            # optimizer.step().
            agent_state_embeds = agent_state_embeds.clone()
            src_states = agent_state_embeds[self.src_indices]   # [E, d]
            dst_states = agent_state_embeds[self.dst_indices]   # [E, d]

            # Broadcast the per-query embedding to every edge so the MLP
            # sees the full (src_state, dst_state, query, src_role,
            # dst_role) context, not just pairwise inner products.
            n_edges = src_states.size(0)
            query_per_edge = query_embed.unsqueeze(0).expand(n_edges, -1)

            state_input = torch.cat(
                [src_states, dst_states, query_per_edge,
                 src_embeds, dst_embeds],
                dim=-1,
            )  # [E, 5*d]
            state_input = self.state_ln(state_input)  # no params, version-safe

            # Functional forward with cloned Linear params: same
            # graph-decoupling trick used for agent_embeddings above so
            # cross-batch pipelining survives optimizer.step()'s in-place
            # update of these weights between launch and backward.
            w1 = self.state_lin1.weight.clone()
            b1 = self.state_lin1.bias.clone()
            w2 = self.state_lin2.weight.clone()
            b2 = self.state_lin2.bias.clone()
            h = F.linear(state_input, w1, b1)
            h = F.gelu(h)
            state_scores = F.linear(h, w2, b2).squeeze(-1)  # [E]
            gating_scores = gating_scores + state_scores

        gating_scores = gating_scores + self.pool_bonus * self.pool_mask

        # routing_bias is a buffer (no grad) but it is mutated in-place by
        # _update_routing_bias() at the end of every realize() call. Under
        # pipelining that mutation also bumps the version of any saved
        # AsStrided view, so detach the indexed slice defensively.
        routing_scores = gating_scores + self.routing_bias[self.dst_indices].detach()
        return routing_scores, gating_scores

    def _update_routing_bias(self):
        """DeepSeek-V3 style auxiliary-loss-free load balancing.

        Adjusts per-agent routing bias based on running load statistics:
        overloaded agents get lower bias, underloaded agents get higher bias.
        """
        with torch.no_grad():
            mean_load = self.agent_load_ema.mean()
            overloaded = (self.agent_load_ema > mean_load).float()
            self.routing_bias -= self.bias_step * (2 * overloaded - 1)

    def compute_batch_balance_loss(
        self, batch_loads: List[torch.Tensor]
    ) -> torch.Tensor:
        """Qwen3-style global batch load balancing loss.

        L = N * sum(f_i^2) where f_i is the fraction of the batch
        routed to agent i.  Penalizes squared imbalance — more
        sensitive to outlier agents than per-sample variance.
        """
        if not batch_loads:
            return torch.tensor(0.0)
        stacked = torch.stack(batch_loads)       # [batch_size, n_agents]
        f = stacked.mean(dim=0)                  # mean load per agent
        f = f / (f.sum() + 1e-8)                 # normalize to fractions
        return len(self.agent_ids) * (f * f).sum()

    def realize(
        self,
        query_text: Optional[str] = None,
        agent_messages: Optional[Dict[str, List[Any]]] = None,
        temperature: float = 1.0,
    ) -> Tuple[Dict[str, List[str]], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Generate a sparse, query-dependent topology via gated routing.

        Implements three MoE-inspired mechanisms:
        - Shared expert: SystemDecision edges are always active
        - Decoupled gating: routing_scores (with dynamic bias) for selection,
          gating_scores (without bias) for weight computation
        - Dynamic bias update: auxiliary-loss-free load balancing

        Returns (edgelist, log_prob, sparse_loss, balance_loss, entropy).

        ``entropy`` is the sum of per-edge Bernoulli entropies on non-decision
        edges. Callers can add ``-beta * entropy`` to the policy loss to keep
        exploration alive and prevent early routing collapse.
        """
        # Compute scores once on the (fast) trainable parameters; selection
        # is then done under no_grad on a detached view so the Top-K decision
        # itself does not propagate gradient, while log_prob / sparse /
        # balance still flow back through the original differentiable
        # gating_scores.
        query_embed = self._encode_query(query_text)
        state_embeds = self._encode_agent_states(agent_messages)
        routing_scores_grad, gating_scores = self._compute_edge_scores(
            query_embed,
            agent_state_embeds=state_embeds,
        )
        routing_scores_grad = routing_scores_grad / temperature
        gating_scores = gating_scores / temperature
        edge_probs = torch.sigmoid(gating_scores)

        non_dec_idx = torch.where(self.decision_mask < 0.5)[0]
        dec_idx = torch.where(self.decision_mask > 0.5)[0]

        with torch.no_grad():
            sel_routing_scores = routing_scores_grad.detach()
            edgelist = defaultdict(list)
            selected = torch.zeros(len(self.potential_connections))

            # Shared expert: always activate all decision edges
            for gi in dec_idx:
                src, dst = self.potential_connections[gi.item()]
                edgelist[src].append(dst)
                selected[gi] = 1.0

            if self.per_receiver_k > 0:
                # Per-receiver Top-k (MoE-token-style): every non-decision
                # receiver independently picks ``per_receiver_k`` incoming
                # senders, so no agent is starved of in-edges.  We group by
                # ``dst_indices`` because dst = receiver under the standard
                # graph convention adopted in __init__.
                non_dec_mask = self.decision_mask < 0.5
                for r in range(len(self.agent_ids)):
                    cand_mask = (self.dst_indices == r) & non_dec_mask
                    candidate_idx = torch.where(cand_mask)[0]
                    if len(candidate_idx) == 0:
                        continue
                    scores = sel_routing_scores[candidate_idx]
                    gumbel = -torch.log(
                        -torch.log(torch.rand_like(scores) + 1e-8) + 1e-8
                    )
                    noisy = scores + gumbel * temperature
                    k = min(self.per_receiver_k, len(candidate_idx))
                    _, top_local = torch.topk(noisy, k)
                    top_global = candidate_idx[top_local]
                    selected[top_global] = 1.0
                    for gi in top_global:
                        src, dst = self.potential_connections[gi.item()]
                        edgelist[src].append(dst)
            else:
                # Legacy global Top-K over all non-decision edges.
                non_dec_routing = sel_routing_scores[non_dec_idx]
                n_select = min(self.top_k + self.n_backup, len(non_dec_idx))

                gumbel = -torch.log(
                    -torch.log(torch.rand_like(non_dec_routing) + 1e-8) + 1e-8
                )
                noisy = non_dec_routing + gumbel * temperature

                _, top_local = torch.topk(noisy, n_select)
                top_global = non_dec_idx[top_local]
                selected[top_global] = 1.0

                for idx in top_global:
                    src, dst = self.potential_connections[idx.item()]
                    edgelist[src].append(dst)

        non_dec_log = (
            selected[non_dec_idx] * torch.log(edge_probs[non_dec_idx] + 1e-8)
            + (1 - selected[non_dec_idx])
            * torch.log(1 - edge_probs[non_dec_idx] + 1e-8)
        ).sum()
        log_prob = non_dec_log

        # Exclude readout (decision) edges from the sparsity penalty: they
        # are always activated, so penalizing their probability simply
        # pushes the decision logit to -inf and destabilizes
        # `system_answer()`.  Only route edges should be sparsified.
        sparse = torch.norm(edge_probs[non_dec_idx], p=2) ** 2

        in_degrees = torch.zeros(len(self.agent_ids))
        for i in range(len(self.potential_connections)):
            if selected[i] > 0:
                in_degrees[self.dst_indices[i]] = (
                    in_degrees[self.dst_indices[i]] + edge_probs[i]
                )
        balance = (
            torch.var(in_degrees, unbiased=True)
            if len(in_degrees) > 1
            else torch.tensor(0.0)
        )

        # Per-edge Bernoulli entropy on non-decision edges. The gradient
        # path uses fast params so this is differentiable w.r.t. theta.
        nd_probs = edge_probs[non_dec_idx]
        entropy = -(
            nd_probs * torch.log(nd_probs + 1e-8)
            + (1 - nd_probs) * torch.log(1 - nd_probs + 1e-8)
        ).sum()

        # --- Update load EMA and dynamic routing bias (uses selected) ---
        with torch.no_grad():
            load = torch.zeros(
                len(self.agent_ids), device=self.agent_load_ema.device
            )
            for i in range(len(self.potential_connections)):
                if selected[i] > 0:
                    load[self.dst_indices[i]] += 1
            # In-place EMA update so the buffer registration is preserved.
            # The previous `self.agent_load_ema = (...)` rebound the
            # attribute to a fresh tensor, silently detaching it from
            # nn.Module's buffer machinery — checkpoint resume reset it to
            # zero on every load, so the dynamic routing bias driven by
            # this EMA was effectively never persistent.
            self.agent_load_ema.mul_(self.load_momentum).add_(
                load, alpha=1.0 - self.load_momentum
            )
        self._update_routing_bias()

        return edgelist, log_prob, sparse, balance, entropy

    def realize_deterministic(
        self,
        query_text: Optional[str] = None,
        agent_messages: Optional[Dict[str, List[Any]]] = None,
        temperature: float = 1.0,
    ) -> Dict[str, List[str]]:
        """Deterministic topology for evaluation (no Gumbel noise).
        Uses routing_scores for selection. SystemDecision edges always active.
        """
        with torch.no_grad():
            query_embed = self._encode_query(query_text)
            state_embeds = self._encode_agent_states(agent_messages)
            routing_scores, _ = self._compute_edge_scores(
                query_embed,
                agent_state_embeds=state_embeds,
            )
            routing_scores = routing_scores / temperature

        non_dec_idx = torch.where(self.decision_mask < 0.5)[0]
        dec_idx = torch.where(self.decision_mask > 0.5)[0]

        edgelist = defaultdict(list)

        # Shared expert: always activate decision edges
        for gi in dec_idx:
            src, dst = self.potential_connections[gi.item()]
            edgelist[src].append(dst)

        if self.per_receiver_k > 0:
            # Per-receiver deterministic Top-k (no Gumbel noise).  Group by
            # ``dst_indices`` since dst = receiver under the graph
            # convention adopted in __init__.
            non_dec_mask = self.decision_mask < 0.5
            for r in range(len(self.agent_ids)):
                cand_mask = (self.dst_indices == r) & non_dec_mask
                candidate_idx = torch.where(cand_mask)[0]
                if len(candidate_idx) == 0:
                    continue
                scores = routing_scores[candidate_idx]
                k = min(self.per_receiver_k, len(candidate_idx))
                _, top_local = torch.topk(scores, k)
                top_global = candidate_idx[top_local]
                for gi in top_global:
                    src, dst = self.potential_connections[gi.item()]
                    edgelist[src].append(dst)
            return edgelist

        # Legacy global Top-K (deterministic).
        effective_k = max(1, int((self.top_k + self.n_backup) * temperature))
        n_select = min(effective_k, len(non_dec_idx))
        _, top_local = torch.topk(routing_scores[non_dec_idx], n_select)
        top_global = non_dec_idx[top_local]

        for idx in top_global:
            src, dst = self.potential_connections[idx.item()]
            edgelist[src].append(dst)

        return edgelist

    def realize_adaptive(
        self,
        query_text: Optional[str] = None,
        agent_messages: Optional[Dict[str, List[Any]]] = None,
        difficulty: float = 0.5,
        temperature: float = 1.0,
    ) -> Tuple[Dict[str, List[str]], torch.Tensor, torch.Tensor, torch.Tensor]:
        """Difficulty-aware routing: harder questions activate more edges.

        difficulty in [0, 1]: 0 = easy (fewer edges), 1 = hard (more edges).
        """
        base_k = max(1, self.top_k // 2)
        extra_k = self.top_k + self.n_backup - base_k
        effective_k = base_k + int(difficulty * extra_k)

        original_top_k = self.top_k
        original_n_backup = self.n_backup
        self.top_k = effective_k
        self.n_backup = 0

        try:
            result = self.realize(
                query_text=query_text,
                agent_messages=agent_messages,
                temperature=temperature,
            )
        finally:
            self.top_k = original_top_k
            self.n_backup = original_n_backup

        return result

    def get_routing_info(
        self,
        query_text: Optional[str] = None,
        agent_messages: Optional[Dict[str, List[Any]]] = None,
    ) -> List[Dict]:
        """Return per-edge routing scores for debugging / visualization."""
        query_embed = self._encode_query(query_text)
        state_embeds = self._encode_agent_states(agent_messages)
        routing_scores, gating_scores = self._compute_edge_scores(
            query_embed,
            agent_state_embeds=state_embeds,
        )
        probs = torch.sigmoid(gating_scores)

        info = []
        for i, (src, dst) in enumerate(self.potential_connections):
            info.append({
                'src_id': src,
                'dst_id': dst,
                'src_role': self.agent_id_to_role.get(src, 'unknown'),
                'dst_role': self.agent_id_to_role.get(dst, 'unknown'),
                'routing_score': routing_scores[i].item(),
                'gating_score': gating_scores[i].item(),
                'prob': probs[i].item(),
                'in_pool': self.pool_mask[i].item() > 0,
            })
        info.sort(key=lambda x: x['routing_score'], reverse=True)
        return info

    # ---- preset topology methods (compatibility with EdgeWiseDistribution) --

    def random_sample_num_edges(self, num_edges: int) -> Dict[str, List[str]]:
        edgelist = defaultdict(list)
        if num_edges > len(self.potential_connections):
            for conn in self.potential_connections:
                edgelist[conn[0]].append(conn[1])
        elif num_edges <= 0:
            raise ValueError("Cannot sample non-positive number of edges")
        else:
            sampled = random.sample(self.potential_connections, num_edges)
            for conn in sampled:
                edgelist[conn[0]].append(conn[1])
            while not edgelist[self.decision_operation_id]:
                for conn in self.potential_connections:
                    if conn[0] == self.decision_operation_id:
                        if random.randint(0, 1) > 0.5:
                            edgelist[conn[0]].append(conn[1])
        return edgelist

    def realize_full(self) -> Dict[str, List[str]]:
        edgelist = defaultdict(list)
        for conn in self.potential_connections:
            edgelist[conn[0]].append(conn[1])
        return edgelist

    def realize_chain(self) -> Dict[str, List[str]]:
        random.shuffle(self.potential_connections)
        edgelist = defaultdict(list)
        nodelist = {}
        node = self.decision_operation_id
        nodelist[node] = 1
        while True:
            found = False
            for conn in self.potential_connections:
                if conn[0] == node and conn[1] not in nodelist:
                    edgelist[conn[0]].append(conn[1])
                    node = conn[1]
                    nodelist[node] = 1
                    found = True
            if not found:
                break
        return edgelist

    def realize_tree(self) -> Dict[str, List[str]]:
        edgelist = defaultdict(list)
        nodelist = {}
        node = None
        while True:
            random.shuffle(self.potential_connections)
            node = self.potential_connections[0][0]
            if node != self.decision_operation_id:
                break
        edgelist[self.decision_operation_id].append(node)
        nodelist[self.decision_operation_id] = 1
        nodelist[node] = 1
        queue = [node]
        while queue:
            root = queue.pop(0)
            for conn in self.potential_connections:
                if conn[0] == root and conn[1] not in nodelist:
                    edgelist[root].append(conn[1])
                    queue.append(conn[1])
                    nodelist[conn[1]] = 1
                    if len(edgelist[root]) == 2:
                        break
        return edgelist

    def realize_star(self) -> Dict[str, List[str]]:
        edgelist = defaultdict(list)
        center = None
        while True:
            random.shuffle(self.potential_connections)
            center = self.potential_connections[0][0]
            if center != self.decision_operation_id:
                break
        edgelist[self.decision_operation_id].append(center)
        for conn in self.potential_connections:
            if conn[0] == center and conn[1] != self.decision_operation_id:
                edgelist[center].append(conn[1])
        return edgelist

    def realize_cycle(self) -> Dict[str, List[str]]:
        edgelist = defaultdict(list)
        random.shuffle(self.potential_connections)
        nodes = []
        for conn in self.potential_connections:
            if (
                conn[0] not in nodes
                and conn[0] != self.decision_operation_id
            ):
                nodes.append(conn[0])
        n = len(nodes)
        for i in range(n):
            edgelist[nodes[i]].append(nodes[(i + 1) % n])
        while not edgelist[self.decision_operation_id]:
            for conn in self.potential_connections:
                if conn[0] == self.decision_operation_id:
                    if random.randint(0, 1) > 0.5:
                        edgelist[conn[0]].append(conn[1])
        return edgelist

    def realize_bicycle(self) -> Dict[str, List[str]]:
        edgelist = defaultdict(list)
        random.shuffle(self.potential_connections)
        nodes = []
        for conn in self.potential_connections:
            if (
                conn[0] not in nodes
                and conn[0] != self.decision_operation_id
            ):
                nodes.append(conn[0])
        n = len(nodes)
        for i in range(n):
            edgelist[nodes[i]].append(nodes[(i + 1) % n])
            edgelist[nodes[(i + 1) % n]].append(nodes[i])
        while not edgelist[self.decision_operation_id]:
            for conn in self.potential_connections:
                if conn[0] == self.decision_operation_id:
                    if random.randint(0, 1) > 0.5:
                        edgelist[conn[0]].append(conn[1])
        return edgelist

    def realize_mask(self, edge_mask: torch.Tensor) -> Dict[str, List[str]]:
        edgelist = defaultdict(list)
        for conn, is_edge in zip(self.potential_connections, edge_mask):
            if is_edge:
                edgelist[conn[0]].append(conn[1])
        while not edgelist[self.decision_operation_id]:
            for conn in self.potential_connections:
                if conn[0] == self.decision_operation_id:
                    if random.randint(0, 1) > 0.5:
                        edgelist[conn[0]].append(conn[1])
        return edgelist
