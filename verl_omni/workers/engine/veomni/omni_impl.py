# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""VeOmni-backed OmniModel diffusion training engine for verl-omni RL loops.

This engine wraps VeOmni's :class:`OmniTrainer` build flow to construct a
multi-module BAGEL OmniModel (text_encoder + siglip_navit + vae +
flow_connector + qwen2_mot), each sub-module independently FSDP2-wrapped.

Unlike :class:`VeOmniDiffusionEngine` (which wraps the single-model
``DiTTrainer``), this engine handles the multi-module composition, per-module
FSDP2 units, and :class:`MultiOptimizer` aggregation that BAGEL's OmniModel
architecture requires.

The engine delegates model-specific forward logic (scheduler, model-input
construction, SDE sampling) to the registered :class:`DiffusionModelBase`
adapter (``BagelDiffusion``), exactly as the FSDP and DiT engines do — so the
RL loop is model-agnostic.

A :class:`BagelOmniModuleWrapper` bridges the OmniModel's graph-based
sub-modules to the simple ``forward(hidden_states, timestep, text_token_ids,
latent_pos_ids) → (velocity,)`` tensor interface that the adapter expects.
"""

import gc
import logging
import os
from contextlib import nullcontext
from typing import Callable, Optional

import torch
import torch.distributed
from tensordict import TensorDict
from torch.distributed.tensor import DTensor
from verl.trainer.config import CheckpointConfig
from verl.utils import tensordict_utils as tu
from verl.utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager
from verl.utils.device import get_device_id, get_device_name
from verl.utils.memory_utils import aggressive_empty_cache
from verl.utils.model import convert_weight_keys
from verl.utils.py_functional import append_to_dict
from verl.utils.torch_dtypes import PrecisionType
from verl.workers.engine.base import BaseEngine, BaseEngineCtx, EngineRegistry
from verl.workers.engine.utils import enable_full_determinism, prepare_micro_batches

from verl_omni.pipelines.utils import build_scheduler, forward_and_sample_previous_step, prepare_model_inputs
from verl_omni.workers.config import (
    DiffusionModelConfig,
    VeOmniOmniEngineConfig,
    VeOmniDiffusionOptimizerConfig,
)

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))
device_name = get_device_name()


class _MultiOptimizerCheckpointAdapter:
    """Adapter that gives VeOmni's thin ``MultiOptimizer`` proxy a
    ``state_dict``/``load_state_dict`` surface for verl's ``FSDPCheckpointManager``.

    VeOmni's ``OmniTrainer`` aggregates per-module optimizers behind a proxy
    (``veomni.trainer.omni.omni_trainer.MultiOptimizer``) that intentionally omits
    ``state_dict``/``load_state_dict`` — VeOmni delegates optimizer checkpointing
    to per-module DCP callbacks. verl-omni's engine instead drives checkpointing
    through verl's ``FSDPCheckpointManager``, which assumes a single optimizer
    with ``state_dict()``. This adapter bridges that gap by exposing each
    sub-optimizer's state dict under its module name, so each can be restored
    verbatim (a flat merge would break ``load_state_dict`` because PyTorch matches
    ``param_groups`` by position/length).

    Every attribute except ``state_dict``/``load_state_dict`` is delegated to the
    underlying proxy, so ``step``/``zero_grad``/``param_groups``/``optimizers``
    and VeOmni's ``_is_multi_optimizer`` flag (used by ``_iter_inner_optimizers``
    in ``offload_optimizer``/``load_optimizer``) keep working unchanged.
    """

    def __init__(self, multi_optimizer):
        self._multi = multi_optimizer

    def __getattr__(self, name):
        return getattr(self._multi, name)

    def state_dict(self):
        return {
            name: opt.state_dict()
            for name, opt in self._multi.optimizers.items()
            if any(len(group.get("params", [])) > 0 for group in opt.param_groups)
        }

    def load_state_dict(self, state_dict):
        for name, opt in self._multi.optimizers.items():
            if name in state_dict:
                opt.load_state_dict(state_dict[name])


@EngineRegistry.register(model_type="diffusion_model", backend=["veomni_omni"], device=["cuda", "npu"])
class VeOmniOmniEngine(BaseEngine):
    """VeOmni-backed OmniModel diffusion training engine for verl-omni RL loops.

    Wraps VeOmni's :class:`OmniTrainer` build flow to construct a multi-module
    BAGEL OmniModel.  Each sub-module is independently FSDP2-wrapped with its
    own device mesh.  A :class:`BagelOmniModuleWrapper` bridges the OmniModel
    to the simple tensor forward interface expected by the RL training adapter.
    """

    def __init__(
        self,
        model_config: DiffusionModelConfig,
        engine_config: VeOmniOmniEngineConfig,
        optimizer_config: VeOmniDiffusionOptimizerConfig,
        checkpoint_config: CheckpointConfig,
    ):
        if model_config.lora_rank > 0 or model_config.lora_adapter_path is not None:
            raise NotImplementedError(
                "VeOmni OmniModel backend does not support LoRA training yet. "
                "Use the existing fsdp/fsdp2 diffusion backend for LoRA runs."
            )
        super().__init__()

        self.model_config = model_config
        self.engine_config = engine_config
        self.optimizer_config = optimizer_config
        self.checkpoint_config = checkpoint_config
        self.mode = None
        self.rank = torch.distributed.get_rank()

        self._init_device_mesh()

        if self.engine_config.full_determinism:
            enable_full_determinism(seed=self.engine_config.seed)

        self._is_offload_param = self.engine_config.param_offload
        self._is_offload_optimizer = self.engine_config.optimizer_offload
        self._is_lora = False

    @property
    def is_param_offload_enabled(self) -> bool:
        return self._is_offload_param

    @property
    def is_optimizer_offload_enabled(self) -> bool:
        return self._is_offload_optimizer

    # ------------------------------------------------------------------
    #  Device mesh / parallel state
    # ------------------------------------------------------------------

    def _init_device_mesh(self):
        from veomni.distributed import parallel_state

        if self.engine_config.ulysses_parallel_size != 1:
            raise NotImplementedError("VeOmni OmniModel backend does not support Ulysses SP yet.")

        world_size = torch.distributed.get_world_size()
        dp_size = world_size // self.engine_config.ulysses_parallel_size
        fsdp_size = self.engine_config.fsdp_size
        if fsdp_size < 0 or fsdp_size >= dp_size:
            dp_replicate_size = 1
            dp_shard_size = dp_size
        else:
            if dp_size % fsdp_size != 0:
                raise ValueError(f"Data parallel size ({dp_size}) must be divisible by fsdp_size ({fsdp_size}).")
            dp_replicate_size = dp_size // fsdp_size
            dp_shard_size = fsdp_size

        self.dp_size = dp_size
        self.dp_replicate_size = dp_replicate_size
        self.dp_shard_size = dp_shard_size

        parallel_state.init_parallel_state(
            dp_size=dp_size,
            dp_replicate_size=dp_replicate_size,
            dp_shard_size=dp_shard_size,
            extra_parallel_sizes=(self.engine_config.expert_parallel_size,),
            ulysses_size=self.engine_config.ulysses_parallel_size,
            dp_mode="fsdp2",
        )

        ps = parallel_state.get_parallel_state()
        self.device_mesh = ps.device_mesh
        self.ulysses_device_mesh = None
        self.ulysses_sequence_parallel_size = self.engine_config.ulysses_parallel_size
        self.use_ulysses_sp = ps.sp_enabled

    # ------------------------------------------------------------------
    #  OmniArguments construction
    # ------------------------------------------------------------------

    def _build_omni_args(self):
        """Build VeOmni ``OmniArguments`` from verl-omni config."""
        from veomni.arguments import (
            AcceleratorConfig,
            FSDPConfig,
            GradientCheckpointingConfig,
            MixedPrecisionConfig,
            OffloadConfig,
            OptimizerConfig,
            OmniArguments,
            OmniTrainingArguments,
        )
        from veomni.arguments.arguments_types_omni import OmniModelArguments, OmniDataArguments

        model_path = self.model_config.local_path
        config_path = self.model_config.config_path or os.path.join(model_path, self.model_config.transformer_subfolder)
        weights_path = config_path

        dp_size = self.dp_size
        dp_replicate_size = self.dp_replicate_size
        dp_shard_size = self.dp_shard_size

        mixed_precision = MixedPrecisionConfig(
            enable=self.engine_config.mixed_precision,
            param_dtype=self.engine_config.mixed_precision_param_dtype,
            reduce_dtype=self.engine_config.mixed_precision_reduce_dtype,
            output_dtype=self.engine_config.mixed_precision_output_dtype,
            cast_forward_inputs=self.engine_config.mixed_precision_cast_forward_inputs,
        )
        fsdp_config = FSDPConfig(
            fsdp_mode="fsdp2",
            reshard_after_forward=self.engine_config.reshard_after_forward,
            forward_prefetch=self.engine_config.forward_prefetch,
            mixed_precision=mixed_precision,
        )
        accelerator = AcceleratorConfig(
            dp_replicate_size=dp_replicate_size,
            dp_shard_size=dp_shard_size,
            ep_size=self.engine_config.expert_parallel_size,
            ulysses_size=self.engine_config.ulysses_parallel_size,
            fsdp_config=fsdp_config,
            offload_config=OffloadConfig(
                enable_activation=self.engine_config.enable_activation_offload,
                activation_gpu_limit=self.engine_config.activation_gpu_limit,
            ),
        )
        optimizer = OptimizerConfig(
            type=self.optimizer_config.optimizer,
            lr=self.optimizer_config.lr,
            lr_min=self.optimizer_config.lr_min,
            lr_start=self.optimizer_config.lr_start,
            lr_warmup_ratio=self.optimizer_config.lr_warmup_steps_ratio,
            lr_decay_style=self.optimizer_config.lr_scheduler_type,
            lr_decay_ratio=self.optimizer_config.lr_decay_ratio,
            weight_decay=self.optimizer_config.weight_decay,
            max_grad_norm=self.optimizer_config.clip_grad,
        )
        train_args = OmniTrainingArguments(
            dyn_bsz=False,
            micro_batch_size=1,
            global_batch_size=dp_size,
            num_train_epochs=1,
            init_device=self.engine_config.init_device,
            broadcast_model_weights_from_rank0=True,
            enable_full_determinism=self.engine_config.full_determinism,
            seed=self.engine_config.seed,
            optimizer=optimizer,
            gradient_checkpointing=GradientCheckpointingConfig(
                enable=self.model_config.enable_gradient_checkpointing,
                enable_reentrant=self.engine_config.enable_reentrant,
            ),
            accelerator=accelerator,

        )
        train_args._train_steps = self.optimizer_config.total_training_steps

        modules_path = self.engine_config.modules_config_path or os.path.join(model_path, "modules_train.yaml")
        train_graph_path = self.engine_config.train_graph_path or os.path.join(model_path, "graph_train.yaml")

        args = OmniArguments(
            model=OmniModelArguments(
                model_path=model_path,
                modules=modules_path,
                train_graph=train_graph_path,
                config_path=config_path,
                model_config={},
                tokenizer_path=(
                    self.model_config.local_tokenizer_path or self.model_config.tokenizer_path or config_path
                ),
                basic_modules=[],
                lora_config={},
                ops_implementation=self._build_ops_config(),
            ),
            data=OmniDataArguments(train_path=model_path, text_keys="messages"),
            train=train_args,
            accelerator=accelerator,
        )
        args._train_steps = self.optimizer_config.total_training_steps
        return args

    def _build_ops_config(self):
        from veomni.arguments import OpsImplementationConfig
        from dataclasses import fields

        ops_fields = {field.name for field in fields(OpsImplementationConfig)}
        ops_kwargs = {
            name: getattr(self.engine_config, name) for name in ops_fields if hasattr(self.engine_config, name)
        }
        return OpsImplementationConfig(**ops_kwargs)

    # ------------------------------------------------------------------
    #  Model / optimizer build
    # ------------------------------------------------------------------

    def _build_model_optimizer(self):
        from veomni.trainer.base import BaseTrainer
        from veomni.trainer.omni.omni_trainer import OmniTrainer
        from veomni.models.seed_omni.modeling_omni import _unwrap_module

        from verl_omni.pipelines.bagel_flow_grpo.veomni_forward_adapter import (
            BagelOmniConfig,
            BagelOmniModuleWrapper,
        )

        args = self._build_omni_args()

        # Create OmniTrainer via __new__ — we only call the build helpers we need
        self.omni_trainer = OmniTrainer.__new__(OmniTrainer)
        self.omni_trainer.base = BaseTrainer.__new__(BaseTrainer)
        self.omni_trainer.base.args = args

        # Distributed setup
        self.omni_trainer.base._setup()

        # Build per-module trainers + compose OmniModel
        self.omni_trainer._build_model()

        # Freeze: only moe_gen parameters are trainable
        self._freeze_non_gen_params()

        # Build per-module optimizers
        self.omni_trainer._build_optimizer()
        self.omni_trainer._build_lr_scheduler()

        # Build training context (fwd/bwd context for activation offloading)
        self.omni_trainer.base._build_training_context()

        # Build SDE scheduler for RL
        self.scheduler = self._build_scheduler()

        # Create wrapper module
        omni_model = self.omni_trainer.base.model

        # Build BagelOmniConfig from sub-module configs
        text_encoder = _unwrap_module(omni_model.get_module("bagel_text_encoder"))
        flow_connector = _unwrap_module(omni_model.get_module("bagel_flow_connector"))
        qwen2_mot = _unwrap_module(omni_model.get_module("bagel_qwen2_mot"))

        bagel_cfg = BagelOmniConfig.from_submodule_configs(
            text_encoder.config,
            flow_connector.config,
            qwen2_mot.config,
        )

        self.module = BagelOmniModuleWrapper(omni_model, bagel_cfg)
        self.optimizer = self.omni_trainer.base.optimizer
        self.lr_scheduler = self.omni_trainer.base.lr_scheduler
        self.model_fwd_context = self.omni_trainer.base.model_fwd_context
        self.model_bwd_context = self.omni_trainer.base.model_bwd_context

    def _freeze_non_gen_params(self):
        """Freeze all parameters except the generation (``moe_gen``) pathway."""
        model = self.omni_trainer.base.model
        for name, param in model.named_parameters():
            param.requires_grad = "moe_gen" in name

        # Cast trainable parameters to fp32 for stable RL training
        for name, param in model.named_parameters():
            if param.requires_grad:
                param.data = param.data.to(torch.float32)

        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        logger.info(
            "VeOmniOmniEngine: trainable=%d / total=%d params (%.2f%%)",
            trainable,
            total,
            100.0 * trainable / max(total, 1),
        )

    def _build_scheduler(self):
        return build_scheduler(self.model_config)

    # ------------------------------------------------------------------
    #  BaseEngine interface
    # ------------------------------------------------------------------

    def initialize(self):
        self._build_model_optimizer()
        # VeOmni's OmniTrainer produces a thin MultiOptimizer proxy that lacks
        # state_dict()/load_state_dict(); wrap it so verl's FSDPCheckpointManager
        # (which calls self.optimizer.state_dict()) can save/load each sub-optimizer.
        if getattr(self.optimizer, "_is_multi_optimizer", False) and not callable(
            getattr(self.optimizer, "state_dict", None)
        ):
            self.optimizer = _MultiOptimizerCheckpointAdapter(self.optimizer)
        self.checkpoint_manager = FSDPCheckpointManager(
            model=self.module,
            optimizer=self.optimizer,
            lr_scheduler=self.lr_scheduler,
            processing_class=self.model_config.get_processor(),
            checkpoint_config=self.checkpoint_config,
            trust_remote_code=self.model_config.trust_remote_code,
        )
        self.to(
            device="cpu",
            model=self._is_offload_param,
            optimizer=self._is_offload_optimizer,
            grad=self._is_offload_param,
        )

    def train_mode(self, **kwargs):
        return EngineTrainModeCtx(self, **kwargs)

    def eval_mode(self, **kwargs):
        return EngineEvalModeCtx(self, **kwargs)

    def get_data_parallel_rank(self):
        from veomni.distributed import parallel_state

        return parallel_state.get_parallel_state().dp_rank

    def get_data_parallel_size(self):
        from veomni.distributed import parallel_state

        return parallel_state.get_parallel_state().dp_size

    def get_data_parallel_group(self):
        from veomni.distributed import parallel_state

        return parallel_state.get_parallel_state().dp_group

    def is_mp_src_rank_with_outputs(self):
        from veomni.distributed import parallel_state

        ps = parallel_state.get_parallel_state()
        return ps.sp_rank == 0 if ps.sp_enabled else True

    # ------------------------------------------------------------------
    #  Forward / backward
    # ------------------------------------------------------------------

    def prepare_model_inputs(self, micro_batch: TensorDict, step: int):
        latents = micro_batch["all_latents"]
        timesteps = micro_batch["all_timesteps"]
        prompt_embeds = micro_batch.get("prompt_embeds", None)
        prompt_embeds_mask = micro_batch.get("prompt_embeds_mask", None)
        negative_prompt_embeds = micro_batch.get("negative_prompt_embeds", None)
        negative_prompt_embeds_mask = micro_batch.get("negative_prompt_embeds_mask", None)
        sp_size = self.ulysses_sequence_parallel_size if self.use_ulysses_sp else 1

        if prompt_embeds is not None and prompt_embeds.is_nested:
            prompt_embeds, prompt_embeds_mask = self._unpad_nested_embeds(prompt_embeds, prompt_embeds_mask)

        if prompt_embeds is not None and sp_size > 1:
            prompt_embeds, prompt_embeds_mask = self._pad_embeds_for_sp(prompt_embeds, prompt_embeds_mask, sp_size)

        if isinstance(negative_prompt_embeds, torch.Tensor) and negative_prompt_embeds.is_nested:
            negative_prompt_embeds, negative_prompt_embeds_mask = self._unpad_nested_embeds(
                negative_prompt_embeds, negative_prompt_embeds_mask
            )

        if isinstance(negative_prompt_embeds, torch.Tensor) and sp_size > 1:
            negative_prompt_embeds, negative_prompt_embeds_mask = self._pad_embeds_for_sp(
                negative_prompt_embeds, negative_prompt_embeds_mask, sp_size
            )

        return prepare_model_inputs(
            module=self.module,
            model_config=self.model_config,
            latents=latents,
            timesteps=timesteps,
            prompt_embeds=prompt_embeds,
            prompt_embeds_mask=prompt_embeds_mask,
            negative_prompt_embeds=negative_prompt_embeds,
            negative_prompt_embeds_mask=negative_prompt_embeds_mask,
            micro_batch=micro_batch,
            step=step,
        )

    def prepare_model_outputs(self, output, micro_batch: TensorDict):
        log_prob, prev_sample_mean, std_dev_t, sqrt_dt = output
        return {
            "log_probs": log_prob,
            "prev_sample_mean": prev_sample_mean,
            "std_dev_t": std_dev_t,
            "sqrt_dt": sqrt_dt,
        }

    def forward_step(self, micro_batch: TensorDict, loss_function, forward_only, step):
        model_inputs, negative_model_inputs = self.prepare_model_inputs(micro_batch=micro_batch, step=step)
        raw_output = forward_and_sample_previous_step(
            module=self.module,
            scheduler=self.scheduler,
            model_config=self.model_config,
            model_inputs=model_inputs,
            negative_model_inputs=negative_model_inputs,
            scheduler_inputs=micro_batch,
            step=step,
        )
        model_output = self.prepare_model_outputs(output=raw_output, micro_batch=micro_batch)

        if loss_function is not None:
            data = tu.get_tensordict(
                {
                    "old_log_probs": micro_batch["old_log_probs"][:, step],
                    "advantages": micro_batch["advantages"][:, step],
                },
            )
            tu.assign_non_tensor(
                data,
                gradient_accumulation_steps=tu.get_non_tensor_data(
                    micro_batch, "gradient_accumulation_steps", default=None
                ),
                sp_size=tu.get_non_tensor_data(micro_batch, "sp_size", default=None),
            )

            if micro_batch.get("ref_log_prob", None) is not None:
                data["ref_log_prob"] = micro_batch["ref_log_prob"][:, step]

            if micro_batch.get("ref_prev_sample_mean", None) is not None:
                data["ref_prev_sample_mean"] = micro_batch["ref_prev_sample_mean"][:, step]

            if micro_batch.get("old_prev_sample_mean", None) is not None:
                data["old_prev_sample_mean"] = micro_batch["old_prev_sample_mean"][:, step]

            loss, metrics = loss_function(model_output=model_output, data=data, dp_group=self.get_data_parallel_group())
        else:
            assert forward_only, "forward_only must be True when loss_function is None"
            loss = torch.tensor(1.0, device=device_name)
            metrics = {}

        output = {
            "model_output": model_output,
            "loss": loss.detach().item(),
            "metrics": metrics,
        }

        return loss, output

    def forward_backward_batch(
        self, data: TensorDict, loss_function: Callable, forward_only: bool = False
    ) -> list[TensorDict]:
        num_timesteps = data["all_timesteps"].shape[1]
        tu.assign_non_tensor(data, sp_size=self.ulysses_sequence_parallel_size)
        tu.assign_non_tensor(data, use_dynamic_bsz=False)

        micro_batches, indices = prepare_micro_batches(
            data=data, dp_group=self.get_data_parallel_group(), same_micro_num_in_dp=True
        )

        gradient_accumulation_steps = len(micro_batches) * num_timesteps
        output_lst = []
        ctx = torch.no_grad() if forward_only else nullcontext()

        for micro_batch in micro_batches:
            micro_batch = micro_batch.to(get_device_id())
            tu.assign_non_tensor(micro_batch, gradient_accumulation_steps=gradient_accumulation_steps)
            meta_info_lst = {"model_output": [], "loss": [], "metrics": []}
            with ctx:
                for step in range(num_timesteps):
                    loss, meta_info = self.forward_step(
                        micro_batch, loss_function=loss_function, forward_only=forward_only, step=step
                    )

                    if not forward_only:
                        loss.backward()

                    for key, val in meta_info.items():
                        meta_info_lst[key].append(val)

            output_lst.append(meta_info_lst)

        return self.postprocess_batch_func(output_lst=output_lst, indices=indices, data=data)

    def postprocess_batch_func(self, output_lst, indices, data: TensorDict):
        model_output = {}
        losses = []
        aggregated_metrics = {}

        for output in output_lst:
            model_output_lst = {}
            if "model_output" in output:
                for model_output_dict in output["model_output"]:
                    for key, val in model_output_dict.items():
                        model_output_lst.setdefault(key, []).append(val)
                for key, val in model_output_lst.items():
                    model_output.setdefault(key, []).append(torch.stack(val, dim=1))

            if "loss" in output:
                losses.append(output["loss"])

            if "metrics" in output:
                for metrics in output["metrics"]:
                    append_to_dict(aggregated_metrics, metrics)

        for key, val in model_output.items():
            model_output[key] = torch.concat(val, dim=0)

        return {
            "model_output": model_output,
            "loss": losses,
            "metrics": aggregated_metrics,
        }

    # ------------------------------------------------------------------
    #  Optimizer
    # ------------------------------------------------------------------

    def optimizer_zero_grad(self):
        self.optimizer.zero_grad()

    def optimizer_step(self):
        assert self.optimizer_config.clip_grad is not None

        # Global gradient clipping over all sub-modules
        grad_norm = self._clip_grad_norm(self.optimizer_config.clip_grad)

        if isinstance(grad_norm, DTensor):
            grad_norm = grad_norm.full_tensor()

        if not torch.isfinite(grad_norm):
            logger.warning("grad_norm is not finite: %s", grad_norm)
            self.optimizer.zero_grad()
        else:
            self.optimizer.step()
        return grad_norm.item()

    def _clip_grad_norm(self, max_norm: float) -> torch.Tensor:
        """Clip gradient norm across all OmniModel sub-modules."""
        from veomni.models.seed_omni.modeling_omni import _unwrap_module
        from veomni.distributed.clip_grad_norm import veomni_omni_module_clip_grad_norm
        from veomni.distributed.parallel_state import get_parallel_state
        import math

        omni_model = self.module.omni
        module_trainers = self.omni_trainer.module_trainers

        module_grad_norms = [
            veomni_omni_module_clip_grad_norm(mt.base.model, mt.parallel_state, max_norm)
            for mt in module_trainers.values()
        ]
        grad_norm = math.sqrt(sum(g * g for g in module_grad_norms)) if module_grad_norms else 0.0
        return torch.tensor(grad_norm, device=device_name)

    def lr_scheduler_step(self):
        self.lr_scheduler.step()
        return self.lr_scheduler.get_last_lr()[0]

    # ------------------------------------------------------------------
    #  Offload
    # ------------------------------------------------------------------

    def to(self, device: str, model: bool = True, optimizer: bool = True, grad: bool = True):
        super().to(device=device, model=model, optimizer=optimizer, grad=grad)

        from veomni.distributed.offloading import (
            load_model_to_gpu,
            load_optimizer,
            offload_model_to_cpu,
            offload_optimizer,
        )

        assert device in (device_name, "cpu")
        if device == device_name:
            if model:
                load_model_to_gpu(self.module, get_device_id())
            if optimizer and self.optimizer is not None:
                load_optimizer(self.optimizer, get_device_id())
            gc.collect()
        elif device == "cpu":
            if model:
                offload_model_to_cpu(self.module)
            if optimizer and self.optimizer is not None:
                offload_optimizer(self.optimizer)

    # ------------------------------------------------------------------
    #  Checkpoint
    # ------------------------------------------------------------------

    def save_checkpoint(
        self,
        local_path: str,
        hdfs_path: Optional[str] = None,
        global_step: int = 0,
        max_ckpt_to_keep: Optional[int] = None,
        **kwargs,
    ) -> None:
        from veomni.distributed.offloading import load_model_to_gpu, offload_model_to_cpu

        origin_device = next(self.module.parameters()).device.type
        if self._is_offload_param or origin_device == "cpu":
            load_model_to_gpu(self.module, get_device_id())

        self.checkpoint_manager.save_checkpoint(
            local_path=local_path,
            hdfs_path=hdfs_path,
            global_step=global_step,
            max_ckpt_to_keep=max_ckpt_to_keep,
        )

        torch.distributed.barrier()
        if self._is_offload_param:
            offload_model_to_cpu(self.module)
        gc.collect()
        aggressive_empty_cache(force_sync=True)

    def load_checkpoint(
        self, local_path: str, hdfs_path: Optional[str] = None, del_local_after_load: int = True, **kwargs
    ) -> None:
        from veomni.distributed.offloading import load_model_to_gpu, offload_model_to_cpu, offload_optimizer

        if self._is_offload_param:
            load_model_to_gpu(self.module, get_device_id())

        self.checkpoint_manager.load_checkpoint(
            local_path=local_path, hdfs_path=hdfs_path, del_local_after_load=del_local_after_load
        )

        torch.distributed.barrier()
        if self._is_offload_param:
            offload_model_to_cpu(self.module)
        if self._is_offload_optimizer:
            offload_optimizer(self.optimizer)

    # ------------------------------------------------------------------
    #  Weight export for rollout sync
    # ------------------------------------------------------------------

    def get_per_tensor_param(self, **kwargs):
        from veomni.distributed.offloading import load_model_to_gpu, offload_model_to_cpu
        from veomni.models.seed_omni.modeling_omni import _unwrap_module

        if self.model_config.lora_rank > 0 or self.model_config.lora_adapter_path is not None:
            raise NotImplementedError("VeOmni OmniModel backend does not support LoRA weight export yet.")

        load_model_to_gpu(self.module, get_device_id())

        # Collect parameters from the OmniModel's sub-modules, remapping
        # fqn prefixes so the rollout's load_weights can consume them.
        omni_model = self.module.omni
        params = {}

        # Map module-name prefixes to the rollout-expected prefix (without "transformer.")
        _MODULE_PREFIX_MAP = {
            "bagel_qwen2_mot": "",
            "bagel_flow_connector": "",
        }

        for name, param in omni_model.named_parameters():
            remapped = name
            for src_prefix, dst_prefix in _MODULE_PREFIX_MAP.items():
                full_prefix = f"{src_prefix}."
                if remapped.startswith(full_prefix):
                    remapped = remapped[len(full_prefix) :]
                    if src_prefix == "bagel_qwen2_mot" and remapped.startswith("model."):
                        remapped = remapped[len("model.") :]
                    if dst_prefix:
                        remapped = f"{dst_prefix}.{remapped}"
                    break

            params[remapped] = param

        params = convert_weight_keys(params, getattr(self.module, "_fsdp_wrapped_module", self.module))

        if self._is_offload_param:
            offload_model_to_cpu(self.module)

        device = get_device_id()
        export_dtype = PrecisionType.to_dtype(self.engine_config.model_dtype)

        def param_generator():
            for name, param in params.items():
                tensor = param.full_tensor() if isinstance(param, DTensor) else param
                tensor = tensor.to(device, non_blocking=True)
                if tensor.is_floating_point() and tensor.dtype != export_dtype:
                    tensor = tensor.to(export_dtype, non_blocking=True)
                yield f"transformer.{name}", tensor

        return param_generator(), None

    def disable_adapter(self):
        return nullcontext()

    # ------------------------------------------------------------------
    #  Nested embed helpers (same as VeOmniDiffusionEngine)
    # ------------------------------------------------------------------

    @staticmethod
    def _unpad_nested_embeds(embeds: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = embeds.size(0)
        max_seq_len = max(embeds.offsets().diff())
        embed_dim = embeds.size(-1)
        embeds = torch.nested.to_padded_tensor(embeds, padding=0, output_size=(batch_size, max_seq_len, embed_dim))
        mask = torch.nested.to_padded_tensor(mask, padding=0, output_size=(batch_size, max_seq_len))
        return embeds, mask

    @staticmethod
    def _pad_embeds_for_sp(embeds: torch.Tensor, mask: torch.Tensor, sp_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = embeds.size(1)
        aligned_seq_len = (seq_len + sp_size - 1) // sp_size * sp_size
        if aligned_seq_len > seq_len:
            pad_len = aligned_seq_len - seq_len
            embeds = torch.nn.functional.pad(embeds, (0, 0, 0, pad_len))
            mask = torch.nn.functional.pad(mask, (0, pad_len))
        return embeds, mask


class EngineEvalModeCtx(BaseEngineCtx):
    def __init__(self, engine: VeOmniOmniEngine, **kwargs):
        super().__init__(engine=engine, mode="eval", **kwargs)

    def __enter__(self):
        assert isinstance(self.engine, VeOmniOmniEngine)
        super().__enter__()
        self.engine.module.eval()

    def __exit__(self, exc_type, exc_value, traceback):
        assert isinstance(self.engine, VeOmniOmniEngine)
        # Reshard FSDP2 sub-modules after eval
        try:
            from torch.distributed.fsdp import FSDPModule

            for mod in self.engine.module.modules():
                if isinstance(mod, FSDPModule):
                    if hasattr(mod, "reshard"):
                        mod.reshard()
        except ImportError:
            pass
        super().__exit__(exc_type, exc_value, traceback)
        gc.collect()
        aggressive_empty_cache(force_sync=True)


class EngineTrainModeCtx(BaseEngineCtx):
    def __init__(self, engine: VeOmniOmniEngine, **kwargs):
        super().__init__(engine=engine, mode="train", **kwargs)

    def __enter__(self):
        assert isinstance(self.engine, VeOmniOmniEngine)
        super().__enter__()
        self.engine.module.train()

    def __exit__(self, exc_type, exc_value, traceback):
        assert isinstance(self.engine, VeOmniOmniEngine)
        self.engine.optimizer_zero_grad()
        super().__exit__(exc_type, exc_value, traceback)
        gc.collect()
        aggressive_empty_cache(force_sync=True)
