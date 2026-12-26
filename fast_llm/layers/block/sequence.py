import collections
import functools
import typing

import torch
import torch.nn

from fast_llm.engine.base_model.base_model import Layer, LayerWithNamespace
from fast_llm.engine.base_model.config import LossDef, ResourceUsageConfig
from fast_llm.engine.config_utils.initialization import init_zeros_
from fast_llm.engine.config_utils.tensor_dim import TensorDim
from fast_llm.engine.distributed.config import DistributedConfig
from fast_llm.engine.distributed.distributed import Distributed
from fast_llm.layers.block.block import BlockBase
from fast_llm.layers.block.config import (
    LOOP_GATE_STORAGE_SIZE,
    BlockKwargs,
    FixedBlockSequenceConfig,
    PatternBlockSequenceConfig,
)
from fast_llm.layers.block.loop_messages import LoopMessageReader
from fast_llm.layers.block.loop_residuals import LoopResidualReader, make_loop_keys
from fast_llm.layers.common.peft.config import PeftConfig
from fast_llm.tensor import ParameterMeta, TensorMeta
from fast_llm.utils import safe_merge_dicts


class FixedBlockSequence[ConfigType: FixedBlockSequenceConfig](BlockBase[ConfigType], torch.nn.ModuleList):
    _config: ConfigType

    def __init__(
        self,
        config: ConfigType,
        distributed_config: DistributedConfig,
        *,
        hidden_dim: TensorDim,
        lr_scale: float | None,
        peft: PeftConfig | None,
        return_last_layer_input: bool = False,
    ):
        super().__init__(
            config,
            distributed_config,
            hidden_dim=hidden_dim,
            lr_scale=lr_scale,
            peft=peft,
        )

        self.extend(
            [
                self._config.block.get_layer(
                    distributed_config,
                    hidden_dim,
                    lr_scale=self._lr_scale,
                    peft=self._peft,
                    **(
                        {"return_input": True}
                        if return_last_layer_input and block_index == self._config.num_blocks - 1
                        else {}
                    ),
                )
                for block_index in range(self._config.num_blocks)
            ]
        )

    @functools.cached_property
    def _layers_with_namespace(self) -> list[Layer]:
        # This needs to be in a property because `module_name` is set after `__init__`.
        # Wrap all blocks in a namespace using the unique module name of the first one.
        namespace = self[0].module_name if self._config.num_blocks > 0 else ""
        return [LayerWithNamespace(sublayer, namespace) for layer in self for sublayer in layer.get_layers()]

    def get_layers(self) -> list["Layer"]:
        return self._layers_with_namespace

    def get_preprocessing_config(self) -> dict[str, typing.Any]:
        return self._layers_with_namespace[0].get_preprocessing_config()

    def preprocess(self, kwargs: dict[str, typing.Any]) -> None:
        kwargs[BlockKwargs.num_blocks_in_sequence] = self._config.num_blocks
        self._layers_with_namespace[0].preprocess(kwargs)

    def get_loss_definitions(self) -> list[LossDef]:
        return self[0].get_loss_definitions() if self._config.num_blocks > 0 else []


class LoopedBlockRange(Layer):
    """Schedule the shared core atomically so all passes use the same ZeRO buffers."""

    def __init__(
        self,
        layers: list[Layer],
        passes: int,
        distributed_config: DistributedConfig,
        *,
        damped: bool = False,
        gated: bool = False,
        message_gated: bool = False,
        loop_residuals: bool = False,
    ):
        super().__init__(distributed_config)
        self._layers = torch.nn.ModuleList(layers)
        self._passes = passes
        self._damped = damped
        self._gated = gated
        self._message_gated = message_gated
        self._loop_residuals = loop_residuals
        self.module_name = layers[0].module_name
        self.layer_count = sum(layer.layer_count for layer in layers)

    def setup(self, distributed: Distributed) -> None:
        super().setup(distributed)
        for layer in self._layers:
            layer.setup(distributed)

    def forward(
        self, input_: torch.Tensor, kwargs: dict, losses: dict | None = None, metrics: dict | None = None
    ) -> torch.Tensor:
        # The attention cache lists are shared across namespaces and indexed in execution order.
        anchor = input_
        is_meta = isinstance(anchor, TensorMeta)
        if self._loop_residuals and not is_meta:
            return self._forward_with_loop_residuals(anchor, kwargs, losses, metrics)
        if self._message_gated and not is_meta:
            return self._forward_with_messages(anchor, kwargs, losses, metrics)
        for pass_index in range(self._passes):
            if pass_index and self._gated and not is_meta:
                gate = self._layers[0].unwrap().loop_gate[0].tanh()
                input_ = anchor + gate * (input_ - anchor)
            pass_input = input_
            for layer in self._layers:
                input_ = layer(input_, kwargs, losses, metrics)
            if self._damped and not is_meta:
                input_ = pass_input + (input_ - pass_input) / self._passes
        return input_

    def _forward_with_loop_residuals(self, anchor, kwargs, losses, metrics):
        core = self._layers[0].unwrap()
        prelude_key, *block_keys = core.loop_residual_keys.unbind(0)
        midpoint = len(self._layers) // 2
        previous_values, previous_keys = (), ()
        for pass_index in range(self._passes):
            sources = (anchor, *previous_values)
            keys = (prelude_key, *previous_keys)
            current_values = ()
            current_keys = tuple(block_keys[2 * pass_index : 2 * (pass_index + 1)])
            for block_index, layers in enumerate((self._layers[:midpoint], self._layers[midpoint:])):
                partial = torch.zeros_like(anchor)
                for layer_index, layer in enumerate(layers):
                    context = (
                        pass_index,
                        sources + current_values,
                        keys + current_keys[:block_index],
                        block_keys[2 * (self._passes + pass_index) + block_index],
                        layer_index > 0,
                    )
                    partial = layer(
                        partial, kwargs, losses, metrics, extra_kwargs={BlockKwargs.loop_residual_sources: context}
                    )
                current_values += (partial,)
            previous_values, previous_keys = current_values, current_keys
        return core.loop_residual_output(0, 0, sources + current_values, keys + current_keys)

    def _forward_with_messages(self, anchor, kwargs, losses, metrics):
        previous = None
        midpoint = len(self._layers) // 2
        for pass_index in range(self._passes):
            input_ = anchor
            for index, layer in enumerate(self._layers):
                if index == midpoint:
                    middle = input_
                extra_kwargs = None if previous is None else {BlockKwargs.loop_message_summaries: previous}
                input_ = layer(input_, kwargs, losses, metrics, extra_kwargs=extra_kwargs)
            if pass_index + 1 < self._passes:
                previous = LoopMessageReader.summarize(middle - anchor, input_ - middle)
        return input_

    def get_compute_usage(self, input_: TensorMeta, kwargs: dict, config: ResourceUsageConfig) -> int:
        return self._passes * sum(layer.get_compute_usage(input_, kwargs, config) for layer in self._layers)


class PatternBlockSequence[ConfigType: PatternBlockSequenceConfig](BlockBase[ConfigType], torch.nn.ModuleList):
    _config: ConfigType

    def __init__(
        self,
        config: ConfigType,
        distributed_config: DistributedConfig,
        *,
        hidden_dim: TensorDim,
        lr_scale: float | None,
        peft: PeftConfig | None,
        return_last_layer_input: bool = False,
    ):
        super().__init__(
            config,
            distributed_config,
            hidden_dim=hidden_dim,
            lr_scale=lr_scale,
            peft=peft,
        )
        self.extend(
            [
                self._config.blocks[name].get_layer(
                    distributed_config,
                    hidden_dim,
                    lr_scale=self._lr_scale,
                    peft=self._peft,
                    **(
                        {"return_input": True}
                        if return_last_layer_input and block_index == self._config.num_blocks - 1
                        else {}
                    ),
                )
                for block_index, name in enumerate(self._config.expanded_pattern)
            ]
        )

        if (loop := config.loop) is not None and loop.gated:
            # Attach to a native block so normal naming, ZeRO and checkpointing own the gate.
            self[loop.start].loop_gate = ParameterMeta.from_dims(
                (TensorDim("loop_gate", LOOP_GATE_STORAGE_SIZE),),
                init_method=init_zeros_,
                weight_decay=False,
                lr_scale=100.0,
            )

        if config.loop is not None and config.loop.message_gate_rank:
            if hidden_dim.size != hidden_dim.global_size or hidden_dim.global_size % 32:
                raise ValueError("Message gates require local, aligned hidden channels.")
            for index in range(config.loop.start, config.loop.end):
                self[index].loop_messages = LoopMessageReader(hidden_dim.global_size, config.loop.message_gate_rank)

        if loop is not None and loop.loop_residuals:
            if hidden_dim.size != hidden_dim.global_size:
                raise ValueError("LoopRes requires local hidden channels.")
            for index in range(loop.start, loop.end):
                self[index].loop_residuals = LoopResidualReader(hidden_dim.global_size, loop.passes, 2)
            self[loop.start].loop_residual_keys = make_loop_keys(hidden_dim.global_size, loop.passes)
            self[loop.start].loop_residual_output = LoopResidualReader(hidden_dim.global_size, 1, 1)

    @functools.cached_property
    def _layers_with_namespace(self) -> list[Layer]:
        # This needs to be in a property because `module_name` is set after `__init__`.
        # Wrap each set of blocks with identical config in a namespace
        # using the unique module name of the first such block.
        return [
            LayerWithNamespace(sublayer, self[self._config.preprocessing_layers[name]].module_name)
            for name, layer in zip(self._config.expanded_pattern, self)
            for sublayer in layer.get_layers()
        ]

    @functools.cached_property
    def _execution_layers(self) -> list[Layer]:
        layers = self._layers_with_namespace
        if (loop := self._config.loop) is None or loop.passes == 1:
            return layers
        if len(layers) != len(self):
            raise ValueError("Looped decoder execution requires one schedulable layer per block.")
        core = LoopedBlockRange(
            layers[loop.start : loop.end],
            loop.passes,
            self._distributed_config,
            damped=loop.damped,
            gated=loop.gated,
            message_gated=bool(loop.message_gate_rank),
            loop_residuals=loop.loop_residuals,
        )
        return [*layers[: loop.start], core, *layers[loop.end :]]

    def get_layers(self) -> list[Layer]:
        return self._execution_layers

    def get_preprocessing_config(self) -> dict[str, typing.Any]:
        return safe_merge_dicts(
            *(
                self._layers_with_namespace[index].get_preprocessing_config()
                for _, index in self._config.preprocessing_layers.items()
            )
        )

    def preprocess(self, kwargs: dict[str, typing.Any]) -> None:
        for name, index in self._config.preprocessing_layers.items():
            kwargs[BlockKwargs.num_blocks_in_sequence] = self._config.expanded_pattern.count(name)
            self._layers_with_namespace[index].preprocess(kwargs)

    def get_loss_definitions(self) -> list[LossDef]:
        # TODO: Prevent name conflicts.
        return sum(
            (
                self[self._config.preprocessing_layers[name]].get_loss_definitions()
                for name, count_ in collections.Counter(self._config.expanded_pattern).items()
            ),
            [],
        )
