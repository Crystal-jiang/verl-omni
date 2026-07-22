# Bagel full-weight RL on VeOmni OmniModel backend (FlowGRPO) with PickScore reward
#
# This script uses the VeOmni OmniModel backend (strategy=veomni_omni) which
# builds BAGEL as a multi-module OmniModel via VeOmni's OmniTrainer — each
# sub-module (text_encoder, siglip_navit, vae, flow_connector, qwen2_mot) is
# independently FSDP2-wrapped with its own device mesh.
#
# Prerequisites:
#   1. Convert the BAGEL checkpoint to split-checkpoint format:
#      python -m veomni.models.seed_omni.modules.bagel.convert_model \
#          --model_path ~/models/ByteDance-Seed/BAGEL-7B-MoT \
#          --output_dir ~/models/ByteDance-Seed/BAGEL-7B-MoT-omni
#
#   2. Copy VeOmni's BAGEL config files (modules_train.yaml, graph_train.yaml)
#      into the split-checkpoint directory, or pass their paths via:
#          veomni_omni_config.modules_config_path=...
#          veomni_omni_config.train_graph_path=...
#
#   3. Preprocess the PickScore dataset:
#      python examples/flowgrpo_trainer/data_process/bagel_pickscore.py \
#          --model_path ~/models/ByteDance-Seed/BAGEL-7B-MoT \
#          --input_dir ~/data/pickscore \
#          --output_dir ~/data/pickscore/bagel
set -x

WORKSPACE=${WORKSPACE:-$HOME}

pickscore_train_path=$WORKSPACE/data/pickscore/bagel/train.parquet
pickscore_test_path=$WORKSPACE/data/pickscore/bagel/test.parquet

BAGEL_DEPLOY_CONFIG=${BAGEL_DEPLOY_CONFIG:-"$(dirname "$0")/bagel_deploy_config.yaml"}

# Split-checkpoint root (must contain bagel_text_encoder/, bagel_qwen2_mot/, etc.)
model_name=${BAGEL_OMNI_MODEL:-~/models/ByteDance-Seed/BAGEL-7B-MoT-omni}
reward_function_path=verl_omni/utils/reward_score/pickscore_reward.py

NUM_GPUS_ACTOR_ROLLOUT_REWARD=4
ROLLOUT_TP=1

ENGINE=vllm_omni

export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0

python3 -m verl_omni.trainer.main_diffusion \
    diffusion/model_engine=veomni_omni_diffusion \
    data.train_files=$pickscore_train_path \
    data.val_files=$pickscore_test_path \
    data.train_batch_size=48 \
    data.max_prompt_length=256 \
    data.trust_remote_code=True \
    algorithm.global_std=False \
    actor_rollout_ref.model.path=$model_name \
    actor_rollout_ref.model.tokenizer_path=$model_name/bagel_text_encoder \
    +actor_rollout_ref.model.architecture=OmniBagelForConditionalGeneration \
    actor_rollout_ref.model.trust_remote_code=True \
    actor_rollout_ref.model.fsdp_layer_prefixes="['layers.']" \
    actor_rollout_ref.actor.optim.lr=1e-4 \
    actor_rollout_ref.actor.optim.weight_decay=0.0001 \
    actor_rollout_ref.actor.ppo_mini_batch_size=24 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=12 \
    actor_rollout_ref.actor.strategy=veomni_omni \
    actor_rollout_ref.actor.veomni_omni_config.param_offload=True \
    actor_rollout_ref.actor.veomni_omni_config.optimizer_offload=True \
    actor_rollout_ref.actor.veomni_omni_config.model_dtype=bfloat16 \
    actor_rollout_ref.actor.veomni_omni_config.attn_implementation=flash_attention_2 \
    actor_rollout_ref.actor.diffusion_loss.clip_ratio=1e-5 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=12 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$ROLLOUT_TP \
    actor_rollout_ref.rollout.name=$ENGINE \
    actor_rollout_ref.rollout.n=16 \
    actor_rollout_ref.rollout.agent.num_workers=$((NUM_GPUS_ACTOR_ROLLOUT_REWARD / ROLLOUT_TP)) \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.layered_summon=True \
    actor_rollout_ref.rollout.pipeline.num_inference_steps=15 \
    actor_rollout_ref.rollout.pipeline.max_sequence_length=256 \
    actor_rollout_ref.rollout.algo.noise_level=1.3 \
    actor_rollout_ref.rollout.algo.sde_type="sde" \
    actor_rollout_ref.rollout.algo.sde_window_size=3 \
    actor_rollout_ref.rollout.algo.sde_window_range="[0,7]" \
    actor_rollout_ref.rollout.val_kwargs.pipeline.num_inference_steps=50 \
    actor_rollout_ref.rollout.val_kwargs.algo.noise_level=0.0 \
    +actor_rollout_ref.rollout.engine_kwargs.vllm_omni.deploy_config=$BAGEL_DEPLOY_CONFIG \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=12 \
    reward.num_workers=1 \
    reward.custom_reward_function.path=$reward_function_path \
    reward.custom_reward_function.name=compute_score_pickscore \
    trainer.logger='["console", "wandb"]' \
    trainer.project_name=flow_grpo \
    trainer.experiment_name=bagel_pickscore_veomni_omni \
    trainer.log_val_generations=8 \
    trainer.val_before_train=False \
    trainer.n_gpus_per_node=$NUM_GPUS_ACTOR_ROLLOUT_REWARD \
    trainer.nnodes=1 \
    trainer.save_freq=30 \
    trainer.test_freq=30 \
    trainer.total_epochs=15 \
    trainer.total_training_steps=300 "$@"
