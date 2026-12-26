import collections
import functools
import typing

import torch
import torch.nn

from fast_llm.engine.base_model.base_model import Layer, LayerWithNamespace
from fast_llm.engine.base_model.config import LossDef, ResourceUsageConfig
from fast_llm.engine.config_utils.tensor_dim import TensorDim
from fast_llm.engine.distributed.config import DistributedConfig
from fast_llm.engine.distributed.distributed import Distributed
from fast_llm.layers.block.block import BlockBase
from fast_llm.layers.block.config import BlockKwargs, FixedBlockSequenceConfig, PatternBlockSequenceConfig
from fast_llm.layers.common.peft.config import PeftConfig
from fast_llm.tensor import TensorMeta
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
        self, layers: list[Layer], passes: int, distributed_config: DistributedConfig, *, damped: bool = False
    ):
        super().__init__(distributed_config)
        self._layers = torch.nn.ModuleList(layers)
        self._passes = passes
        self._damped = damped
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
        for _ in range(self._passes):
            pass_input = input_
            for layer in self._layers:
                input_ = layer(input_, kwargs, losses, metrics)
            if self._damped and not isinstance(pass_input, TensorMeta):
                input_ = pass_input + (input_ - pass_input) / self._passes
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
            layers[loop.start : loop.end], loop.passes, self._distributed_config, damped=loop.damped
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
