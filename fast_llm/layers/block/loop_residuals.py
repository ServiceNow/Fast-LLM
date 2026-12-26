"""Block LoopRes reads over current-pass and immediately preceding-pass residuals."""

import torch

from torch.utils.checkpoint import checkpoint

from fast_llm.engine.config_utils.initialization import init_normal_, init_ones_, init_zeros_
from fast_llm.engine.config_utils.tensor_dim import TensorDim
from fast_llm.tensor import ParameterMeta


class LoopResidualReader(torch.nn.Module):
    def __init__(self, hidden_size: int, passes: int, branches: int):
        super().__init__()
        dims = (
            TensorDim("loop_residual_pass", passes),
            TensorDim("loop_residual_branch", branches),
            TensorDim("loop_residual_channel", hidden_size),
        )
        self.content_query = ParameterMeta.from_dims(dims, init_method=init_zeros_, weight_decay=False)
        self.loop_query = ParameterMeta.from_dims(dims, init_method=init_zeros_, weight_decay=False)
        self.content_norm = ParameterMeta.from_dims(dims[1:], init_method=init_ones_, weight_decay=False)

    @staticmethod
    def _read(content_query, loop_query, norm, loop_keys, *values):
        content_query = content_query.float() * norm.float()
        loop_scores = loop_keys.float() @ loop_query.float()
        scores = torch.stack(
            [
                (value.float() @ content_query) * torch.rsqrt(value.float().square().mean(-1) + 1e-6)
                for value in values
            ],
            dim=-1,
        )
        weights = (scores + loop_scores).softmax(dim=-1)
        return sum(v.float() * w.unsqueeze(-1) for v, w in zip(values, weights.unbind(-1), strict=True)).to(values[0].dtype)

    def forward(self, pass_index, branch, values, keys):
        inputs = (
            self.content_query[pass_index, branch],
            self.loop_query[pass_index, branch],
            self.content_norm[branch],
            torch.stack(keys),
            *values,
        )
        # Recompute the normalized residual reads instead of retaining each source
        # at full precision for every sublayer until backward.
        if torch.is_grad_enabled() and self.training:
            return checkpoint(self._read, *inputs, use_reentrant=False, preserve_rng_state=False)
        return self._read(*inputs)


def make_loop_keys(hidden_size: int, passes: int) -> ParameterMeta:
    return ParameterMeta.from_dims(
        (TensorDim("loop_residual_source", 1 + 4 * passes), TensorDim("loop_residual_channel", hidden_size)),
        init_method=init_normal_(std=1.0), weight_decay=False,
    )
