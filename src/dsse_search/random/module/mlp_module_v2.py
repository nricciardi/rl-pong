from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from ray.rllib.core.columns import Columns
from ray.rllib.core.rl_module.apis import ValueFunctionAPI
from ray.rllib.core.rl_module.torch import TorchRLModule
from ray.rllib.utils.annotations import override
from ray.rllib.utils.typing import TensorType

from common.network import build_mlp


class DsseSearchMlpV2RLModule(TorchRLModule, ValueFunctionAPI):
    """
    Custom RLModule that processes the probability map using learnable positional queries.
    Input per cell: (query_vector, probability) instead of (x, y, probability).
    """

    @override(TorchRLModule)
    def setup(self) -> None:
        n_actions = self.action_space.n
        
        # Observation space analysis
        # Assuming observation_space[1] is the probability matrix Box(rows, cols)
        probability_matrix_space = self.observation_space[1]
        drone_coordinates_space = self.observation_space[0]
        
        rows, cols = probability_matrix_space.shape
        
        # Dimensions
        drone_input_dim = len(drone_coordinates_space)
        grid_embedding_dim = self.model_config.get("grid_embedding_dim")
        
        # New Hyperparameter: Dimension of the learnable query vector q
        self.query_dim = self.model_config.get("query_dim", 4) 
        
        # Grid encoder input: query_dim (q) + 1 (P)
        grid_point_input_dim = self.query_dim + 1
        
        # Configuration
        encoder_mlp_hiddens = self.model_config.get("grid_encoder_mlp_hiddens")
        encoder_mlp_dropout = self.model_config.get("grid_encoder_mlp_dropout")
        main_mlp_hiddens = self.model_config.get("mlp_hiddens")
        mlp_dropout = self.model_config.get("mlp_dropout")

        # --- Learnable Positional Queries ---
        # A unique learnable vector for every cell in the grid (Rows, Cols, QueryDim)
        self.positional_query = nn.Parameter(torch.randn(rows, cols, self.query_dim))
        
        # 1. Grid Cell Encoder (Shared MLP)
        # Processes every (q, p) pair independently.
        self.grid_cell_encoder = nn.Sequential(
            *build_mlp(
                mlp_hiddens=encoder_mlp_hiddens,
                input_dim=grid_point_input_dim,
                dropout=encoder_mlp_dropout
            )
        )

        # 2. Fusion Network
        fusion_input_dim = drone_input_dim + grid_embedding_dim
        
        self.fusion_network = nn.Sequential(
            *build_mlp(
                mlp_hiddens=main_mlp_hiddens,
                input_dim=fusion_input_dim,
                dropout=mlp_dropout
            )
        )

        output_dim = main_mlp_hiddens[-1]

        # Heads
        self.action_head = nn.Linear(output_dim, n_actions)
        nn.init.orthogonal_(self.action_head.weight, gain=0.01)

        self.value_head = nn.Linear(output_dim, 1)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)

    def _compute_embeddings_and_logits(self, batch: Dict[str, Any]):
        
        observation = batch[Columns.OBS]
        drone_coordinates, probability_matrix = observation

        # --- Probability Matrix Processing ---
        if not torch.is_tensor(probability_matrix):
            probability_matrix = torch.from_numpy(probability_matrix)

        if probability_matrix.dim() == 2:
            probability_matrix = probability_matrix.unsqueeze(0)

        probability_matrix = probability_matrix.float() # (Batch, Rows, Cols)
        batch_size, rows, cols = probability_matrix.shape
        
        # 1. Prepare Learnable Queries (q)
        # Expand learnable parameters to match batch size: (Batch, Rows, Cols, QueryDim)
        queries_expanded = self.positional_query.unsqueeze(0).expand(batch_size, -1, -1, -1)
        
        # 2. Prepare Probabilities (P)
        # Add feature dimension: (Batch, Rows, Cols, 1)
        probs_expanded = probability_matrix.unsqueeze(-1)
        
        # 3. Concatenate to form (q, P)
        # Shape: (Batch, Rows, Cols, QueryDim + 1)
        grid_inputs = torch.cat([queries_expanded, probs_expanded], dim=-1)
        
        # Flatten spatial dimensions: (Batch, Rows*Cols, QueryDim + 1)
        flattened_grid_points = grid_inputs.view(batch_size, rows * cols, -1)

        # Process points and aggregate features
        # Encode: (Batch, N, In) -> (Batch, N, Out)
        point_embeddings = self.grid_cell_encoder(flattened_grid_points)
        
        # Global Max Pooling: (Batch, N, Out) -> (Batch, Out)
        map_embedding, _ = torch.max(point_embeddings, dim=1)

        # --- Drone Coordinates Processing ---
        if not torch.is_tensor(drone_coordinates):
            drone_coordinates = torch.from_numpy(drone_coordinates)
        
        if drone_coordinates.dim() == 1:
            drone_coordinates = drone_coordinates.unsqueeze(0)

        drone_coordinates = drone_coordinates.float()

        # --- Feature Fusion ---
        fusion_input = torch.cat([drone_coordinates, map_embedding], dim=-1)
        
        embeddings = self.fusion_network(fusion_input)
        logits = self.action_head(embeddings)

        return embeddings, logits

    @override(TorchRLModule)
    def _forward(self, batch: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        _, logits = self._compute_embeddings_and_logits(batch)
        return {
            Columns.ACTION_DIST_INPUTS: logits,
        }

    @override(TorchRLModule)
    def _forward_train(self, batch: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        embeddings, logits = self._compute_embeddings_and_logits(batch)
        return {
            Columns.ACTION_DIST_INPUTS: logits,
            Columns.EMBEDDINGS: embeddings,
        }

    @override(ValueFunctionAPI)
    def compute_values(self, batch: Dict[str, Any], embeddings: Optional[Any] = None) -> TensorType:
        if embeddings is None:
            embeddings, _ = self._compute_embeddings_and_logits(batch)
        return self.value_head(embeddings).squeeze(-1)