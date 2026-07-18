from .explainer import Explainer, ExplainerCore
import torch
import torch.nn as nn
import torch.nn.functional as F

from .explanation import NodeExplanation, NodeExplanationCombination
from .prepare_explanation_for_node_scores import standard_explanation
from .prepare_explanation_for_node_dataset_scores import prepare_explanation_fn_for_node_dataset_scores
from .prepare_combined_explanation_for_node_dataset_scores import prepare_combined_explanation_fn_for_node_dataset_scores
from .node_dataset_scores import node_dataset_scores


class PGExplainerNodeCore(ExplainerCore):
    def __init__(self, config):
        super().__init__(config)

        self.subgraph_cache = {}

    def _set_hook_for_embedding(self):
        """
        Set hook to extract the embeddings from the model
        """
        def hook_fn(module, input, output):
            self.temp_embeddings = input

        # > register hook to the final linear layer, use model.children() to find the layer
        module = list(self.model.children())[-1]
        self.hook_handle = module.register_forward_hook(hook_fn)


    def _clear_temp_embeddings(self):
        if hasattr(self, 'temp_embeddings'):
            del self.temp_embeddings

    def _remove_hook(self):
        if hasattr(self, 'hook_handle'):
            self.hook_handle.remove()
            del self.hook_handle

    def init_params_node_level(self, train_nodes=None):
        """
        Initialize explainer MLP and cache all training subgraphs
        """
        self._set_hook_for_embedding()

        # > if the train node list is provided, cache all subgraphs in advance
        if train_nodes is not None:
            self._cache_all_subgraphs(train_nodes)
        
        # > get the feature dims with the 1st node
        if train_nodes:
            self.node_id = train_nodes[0]
        gs, features = self.extract_neighbors_input()

        # > get the actual embedding dimension from the model
        with torch.no_grad():
            _ = self.model.custom_forward(lambda m: (gs, features))
            embeddings = self.temp_embeddings
            self.embedding_dim = embeddings.shape[1]  # > use embedding dimension not feature dimension
        print(f"Embedding dimension: {self.embedding_dim}")
        
        self.elayers = nn.ModuleList()
        for _ in range(len(gs)):
            self.elayers.append(
                nn.Sequential(
                    nn.Linear(self.embedding_dim * 3, 64),
                    nn.ReLU(),
                    nn.Linear(64, 1)
                ).to(self.device)
            )

        # > better MLP initialization
        for layers in self.elayers:
            for layer in layers:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight, gain=0.1)
                    nn.init.zeros_(layer.bias)
        self.elayers.train()

        # > loss coefficients
        self.tmp = self.config.get("tmp", 0.1)
        self.sample_bias = self.config.get("sample_bias", 0.2)
        self.coeffs = {
            "size": self.config.get("coff_size", 0.01),
            "weight_decay": self.config.get("weight_decay", 0.005),
            "ent": self.config.get("coff_ent", 0.1),
            "connect": self.config.get("coff_connect", 0.0),
            "budget": self.config.get("budget", -1)
        }

    def _cache_all_subgraphs(self, node_list):
        """
        Cache all caches of all nodes to avoid repetitive computation
        """
        print(f"Caching subgraphs for {len(node_list)} nodes...")

        # > Pre-compute all embeddings ONCE
        with torch.no_grad():
            for i, node_id in enumerate(node_list):
                if i % 20 == 0:
                    print(f"Cached {i}/{len(node_list)} nodes...")
            #for node_id in node_list:
                if node_id not in self.subgraph_cache:
                    self.node_id = node_id
                    # > clear the previously cached 
                    self._clear_node_cache()
                    # > construct and cache the subgraph
                    gs, features = self._extract_and_cache_neighbors(node_id)

                    # > pre-compute embeddings for this subgraph
                    _ = self.model.custom_forward(lambda m: (gs, features))
                    embeddings = self.temp_embeddings
                    embeddings = embeddings.detach().cpu()  # store as CPU tensor

                    # > cache the infos
                    self.subgraph_cache[node_id] = {
                        'gs': [g.cpu() for g in gs],
                        'features': features.cpu(),
                        'embeddings': embeddings,
                        'mapped_node_id': self.mapping_node_id(),
                        'used_nodes': getattr(self, 'used_nodes', None),
                        'recovery_dict': getattr(self, 'recovery_dict', None),
                        '_quick_transfer': getattr(self, '_quick_transfer', None)
                    }
        print(f"Subgraph caching completed!")

    def _clear_node_cache(self):
        """
        Clear all the relevant cache of this node
        """
        self.neighbor_input = {}
        for attr in ("used_nodes", "recovery_dict", "_quick_transfer", "mapped_node_id"):
            if hasattr(self, attr):
                delattr(self, attr)

    def _extract_and_cache_neighbors(self, node_id):
        """
        Extract and cache the neighbor subgraphs
        """
        # temp node_id
        old_node_id = getattr(self, 'node_id', None)
        self.node_id = node_id
        
        # > do not use extracted neighbors, return the full graph
        if not self.config.get('extract_neighbors', True):
            gs, features = self.model.standard_input()
            self.neighbor_input = {"gs": gs, "features": features}
            self.node_id = old_node_id
            return gs, features

        # > Extract n-hop neighbors
        self.n_hop = self.config.get('n_hop', 2)
        gs, features = self.model.standard_input()

        used_nodes_set = set()
        for g in gs:
            indices = g.indices()
            current_nodes = [node_id]
            for _ in range(self.n_hop):
                new_current_nodes = set()
                for node in current_nodes:
                    mask = (indices[0] == node) | (indices[1] == node)
                    used_nodes_set.update(indices[0][mask].tolist())
                    used_nodes_set.update(indices[1][mask].tolist())
                    new_current_nodes.update(indices[0][mask].tolist())
                    new_current_nodes.update(indices[1][mask].tolist())
                current_nodes = list(new_current_nodes)

        self.used_nodes = sorted(list(used_nodes_set))
        self.recovery_dict = {node: i for i, node in enumerate(self.used_nodes)}
        
        # > construct quick transfer tensor
        self._quick_transfer = torch.zeros(len(features), dtype=torch.long).to(self.device)
        for i, node in enumerate(self.used_nodes):
            self._quick_transfer[node] = i

        # > reconstruct subgraph sparse adj matrix
        temp_used_nodes_tensor = torch.tensor(self.used_nodes).to(self.device)
        new_gs = []
        for g in gs:
            indices = g.indices()
            if self.n_hop == 1:
                # only keep the edges connected to the target node
                mask = (indices[0] == self.node_id) | (indices[1] == self.node_id)
            else:
                # we do not strict to only keep the edges in the paths between the target node and its neighbors, but keep all edges among
                # the used nodes. This is to avoid too much computation in finding the corresponding edges.
                mask = torch.isin(indices[0], temp_used_nodes_tensor) & \
                    torch.isin(indices[1], temp_used_nodes_tensor)
            new_indices = torch.stack(
                [self._quick_transfer[indices[0][mask]], self._quick_transfer[indices[1][mask]]],
                dim=0
            ).to(self.device)
            new_values = g.values()[mask]
            shape = torch.Size([len(self.used_nodes), len(self.used_nodes)])
            new_gs.append(torch.sparse_coo_tensor(new_indices, new_values, shape))

        sub_features = features[self.used_nodes]
        self.neighbor_input = {"gs": new_gs, "features": sub_features}
        
        self.node_id = old_node_id
        return new_gs, sub_features
    
    def extract_neighbors_input(self):
        """
        Extract neighbor subgraphs from cache
        """
        # > check cache first
        if self.node_id in self.subgraph_cache:
            cached = self.subgraph_cache[self.node_id]
            # > restore the attributes of the cache
            self.used_nodes = cached['used_nodes']
            self.recovery_dict = cached['recovery_dict']
            self._quick_transfer = cached['_quick_transfer']
            self.mapped_node_id = cached['mapped_node_id']
            self.neighbor_input = {"gs": [g.to(self.device) for g in cached['gs']], "features": cached['features'].to(self.device)}
            return self.neighbor_input['gs'], self.neighbor_input['features']
        
        # > if no cache, use the original method
        return self._extract_and_cache_neighbors(self.node_id)
    
    def concrete_sample(self, log_alpha, beta=1.0, training=True):
        """Concrete distribution for edge mask sampling"""
        if training:
            bias = self.sample_bias
            #noise = torch.rand_like(log_alpha) * (1.0 - 2 * bias) + bias
            random_noise = torch.rand_like(log_alpha) * (1.0 - 2 * bias) + bias
            random_noise = random_noise.clamp(min=1e-7, max=1-1e-7)  # to avoid log(0)
            gate_inputs = torch.log(random_noise) - torch.log(1.0 - random_noise)
            gate_inputs = (gate_inputs + log_alpha) / beta
            gate_inputs = torch.sigmoid(gate_inputs)
        else:
            gate_inputs = torch.sigmoid(log_alpha)
        return gate_inputs

    def forward_node_level(self):
        # Check if embeddings are cached
        if self.node_id in self.subgraph_cache and 'embeddings' in self.subgraph_cache[self.node_id]:
            cached = self.subgraph_cache[self.node_id]
            gs = cached['gs']
            features = cached['features']
            embeddings = cached['embeddings'].to(self.device)  # Use pre-computed embeddings
        else:
            # Fall back to computing embeddings on the fly
            gs, features = self.extract_neighbors_input()
            with torch.no_grad():
                _ = self.model.custom_forward(lambda m: (gs, features))
                embeddings = self.temp_embeddings
                embeddings = embeddings.detach()

        target_dtype = torch.float32

        new_gs = []
        masks = []

        for idx, g in enumerate(gs):
            g = g.coalesce()
            edge_index = g.indices().long()
            # adj = g.to_dense().to(target_dtype)

            src, dst = edge_index
            edge_embeddings = torch.cat([embeddings[src], embeddings[dst],
                                         self.mapping_node_id().unsqueeze(0).repeat(src.shape[0], 1)], dim=-1)

            log_alpha = self.elayers[idx](edge_embeddings).squeeze()

            log_alpha = log_alpha.squeeze(-1)
            log_alpha = torch.clamp(log_alpha, min=-5.0, max=5.0)

            # > sample the edge mask
            temp = 1.0 if not hasattr(self, 'current_epoch') else max(0.1, 1.0 - self.current_epoch * 0.02)
            edge_mask = self.concrete_sample(log_alpha, beta=temp, training=self.elayers[idx].training)

            mask = torch.sparse_coo_tensor(
                g._indices(), edge_mask, g.shape
            ).to(target_dtype)
            masks.append(edge_mask)
            mask = (mask + mask.T) / 2.0
            mask = mask.coalesce()
            masked_g = g * mask
            new_gs.append(masked_g)

        output = self.model.custom_forward(lambda m: (new_gs, features))
        return self._get_loss(output, masks, gs)
    
    def _get_loss(self, output, masks, gs):
        """
        Compute the loss for PGExplainer
        """
        loss = 0.0
        # > prediction loss
        target_class = self._target_class_for_node(self.node_id)
        logit = output[self.mapping_node_id()]
        logit = F.softmax(logit, dim=0)
        logit = logit.clamp(min=1e-6)
        pred_loss = -torch.log(logit[target_class])
        loss += pred_loss

        if self.coeffs['budget'] > 0:
            # > budget loss
            total_size = 0.0
            for mask in masks:
                total_size += torch.sum(mask)
            budget_loss = F.relu(total_size - self.coeffs['budget'])
            loss += self.coeffs['size'] * budget_loss
        else:
            total_size = 0.0
            for mask in masks:
                total_size += torch.sum(mask)
            loss += self.coeffs['size'] * total_size

        # > entropy loss
        ent_loss = 0.0
        # scale = 0.99
        scale_times = 0.98  # 2 * scale - 1 = 0.98
        scale_bias = 0.01 # 1 - scale = 0.01

        for mask in masks:
            mask = mask * scale_times + scale_bias
            mask = mask.clamp(min=1e-6, max=1-1e-6)
            ent = - mask * torch.log(mask + 1e-15) - (1 - mask) * torch.log(1 - mask + 1e-15)
            ent_loss += torch.mean(ent)
        loss += self.coeffs['ent'] * ent_loss

        # > weight decay loss
        weight_decay_loss = 0.0
        for layer in self.elayers:
            for param in layer.parameters():
                if len(param.shape) >= 2:  # only apply weight decay on weight matrices, not bias
                    weight_decay_loss += torch.norm(param)
        loss += self.coeffs['weight_decay'] * weight_decay_loss

        connect_loss = 0.0
        if self.coeffs['connect'] > 0.0 and self.coeffs['budget'] > 0:
            for mask, g in zip(masks, gs):
                adj = torch.sparse_coo_tensor(g._indices(), mask, g.shape).to_dense()
                deg = torch.sum(adj, dim=1)
                deg = deg.unsqueeze(-1)
                D_inv = torch.diag(1.0 / (deg.squeeze() + 1e-7))
                A_hat = D_inv @ adj
                I = torch.eye(A_hat.shape[0]).to(self.device)
                P = I - A_hat
                u = torch.ones((A_hat.shape[0], 1)).to(self.device)
                Pu = P @ u
                connect_loss += torch.norm(Pu)

            loss += self.coeffs['connect'] * connect_loss

        return loss




    def explain(self, model, node_id): 
        pass


class PGExplainerMeta(Explainer):
    def __init__(self, config):
        super().__init__(config)

    def explain(self, model, **kwargs):
        self.model = model
        if self.model.dataset.single_graph:
            return self.node_level_explain(**kwargs)
        else:
            return self.graph_level_explain(**kwargs)

    def node_level_explain(self, **kwargs):
        """Node level explanation. Explain multiple nodes by just training once"""
        # > core explainer
        explainer_core = self.core_class()(self.config)
        explainer_core.to(self.device)
        explainer_core.model = self.model

        explainer_core.fit_node_level()
        
        # > explain the test nodes
        result = []
        test_labels = self.model.dataset.labels[2]
        
        if kwargs.get('max_nodes', None) is not None \
            and kwargs.get('max_nodes') < len(test_labels):
            test_labels = test_labels[:kwargs.get('max_nodes')]
        
        for idx, _ in test_labels:
            explanation = explainer_core.explain(self.model, node_id=idx)
            result.append(explanation)
        
        # > evaluate results
        self.result = self.construct_explanation(result)
        self.evaluate()
        self.save_summary()
        return self.eval_result

    def explain_selected_nodes(self, model, selected_nodes):
        self.model = model
        result = []
        test_labels = self.model.dataset.labels[2]
        for idx, label in test_labels:
            if idx in selected_nodes:
                explain_node = self.core_class()(self.config)
                explain_node.to(self.device)
                explanation = explain_node.explain(self.model, node_id=idx)
                result.append(explanation)

        result = self.construct_explanation(result)
        self.result = result
        self.evaluate()
        self.save_summary()

        return result

    def construct_explanation(self, result):
        """Combine all the explanation of all the nodes"""
        result = NodeExplanationCombination(node_explanations=result)
        if self.config.get("control_data"):
            result.control_data = self.config["control_data"]
        return result

    def graph_level_explain(self, **kwargs):
        pass

    def evaluate(self):
        eval_result = {}
        if self.config.get('eval_metrics', None) is not None:
            for metric in self.config['eval_metrics']:
                self.result = prepare_combined_explanation_fn_for_node_dataset_scores[
                    metric](self.result, self)
                eval_result[metric] = node_dataset_scores[metric](self.result)

        self.eval_result = eval_result
        return eval_result

    def save_summary(self):
        if self.config.get('summary_path', None) is not None:
            import os
            os.makedirs(os.path.dirname(self.config['summary_path']), exist_ok=True)
            import json
            with open(self.config['summary_path'], 'w') as f:
                json.dump(self.eval_result, f)

    def save_explanation(self, **kwargs):
        if self.config.get('explanation_path', None) is not None:
            import os
            os.makedirs(self.config['explanation_path'], exist_ok=True)
            self.result.save(self.config['explanation_path'], **kwargs)

    def core_class(self):
        return PGExplainerNodeCore