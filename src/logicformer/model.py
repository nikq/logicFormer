from __future__ import annotations

import torch
from torch import nn


class CausalTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        sequence_length: int,
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_feedforward: int,
        dropout: float,
    ):
        super().__init__()
        self.sequence_length = sequence_length
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(sequence_length, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, time]")
        time = input_ids.shape[1]
        if time > self.sequence_length:
            raise ValueError(
                f"input length {time} exceeds sequence_length {self.sequence_length}"
            )

        positions = torch.arange(time, device=input_ids.device).unsqueeze(0)
        hidden = self.token_embedding(input_ids) + self.position_embedding(positions)
        mask = self._causal_mask(time, input_ids.device)
        hidden = self.transformer(hidden, mask=mask)
        hidden = self.norm(hidden)
        return self.head(hidden)

    @staticmethod
    def _causal_mask(time: int, device: torch.device) -> torch.Tensor:
        return torch.triu(
            torch.full((time, time), float("-inf"), device=device),
            diagonal=1,
        )
