"""Previous-pass message attention and input-dependent decoder gates."""

import torch
import torch.nn.functional as F

from fast_llm.engine.config_utils.initialization import init_normal_, init_zeros_
from fast_llm.engine.config_utils.tensor_dim import TensorDim
from fast_llm.tensor import ParameterMeta

LOOP_MESSAGE_BRANCHES = ("query", "key", "value", "mlp")


class LoopMessageGate(torch.nn.Module):
    def __init__(self, hidden_size: int, rank: int):
        super().__init__()
        self.down = ParameterMeta.from_dims(
            (TensorDim("loop_gate_rank", rank), TensorDim("loop_gate_input", 2 * hidden_size)),
            init_method=init_normal_(std=(2 * hidden_size) ** -0.5),
        )
        self.up = ParameterMeta.from_dims(
            (TensorDim("loop_gate_output", 2 * hidden_size), TensorDim("loop_gate_rank", rank)),
            init_method=init_zeros_,
        )

    def forward(self, current: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        gate_input = torch.cat((_normalize(current), _normalize(message)), dim=-1)
        latent = F.linear(gate_input, self.down)
        forget, add = F.linear(latent, self.up).float().tanh().chunk(2, dim=-1)
        return ((1 - forget) * current + add * message).to(current.dtype)


def _normalize(value: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(value.float(), (value.size(-1),), eps=1e-6).to(value.dtype)


class LoopMessageReader(torch.nn.Module):
    def __init__(self, hidden_size: int, rank: int):
        super().__init__()
        self.read_queries = ParameterMeta.from_dims(
            (TensorDim("loop_message_branch", len(LOOP_MESSAGE_BRANCHES)), TensorDim("loop_hidden", hidden_size)),
            init_method=init_zeros_,
        )
        self.gates = torch.nn.ModuleDict({name: LoopMessageGate(hidden_size, rank) for name in LOOP_MESSAGE_BRANCHES})

    def read(self, summaries: torch.Tensor) -> tuple[torch.Tensor, ...]:
        # Both summaries refer to the current token position in the preceding pass.
        weights = F.linear(summaries, self.read_queries).float().mul(self.read_queries.size(-1) ** -0.5)
        weights = weights.softmax(dim=-2).to(summaries.dtype)
        return tuple((weights.transpose(-1, -2) @ summaries).unbind(dim=-2))

    @staticmethod
    def summarize(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
        return torch.stack((_normalize(first), _normalize(second)), dim=-2)
