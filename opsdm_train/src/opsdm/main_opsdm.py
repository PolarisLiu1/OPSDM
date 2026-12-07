"""Hydra entry point for OPSDM (PersonaMem memory chunk) training."""

import logging
import os
import socket

import hydra
import ray

from opsdm.dataset_util import configured_val_files
from opsdm.ray_init_util import init_ray_from_config

logger = logging.getLogger(__name__)


@hydra.main(config_path="config", config_name="opsdm_trainer", version_base=None)
def main(config):
    run_opsdm(config)


def run_opsdm(config):
    init_ray_from_config(config)

    # CPU-only Ray actors get CUDA_VISIBLE_DEVICES="" which breaks BGE embedding.
    # Do NOT request num_gpus here: a fractional GPU can land on the replay vLLM
    # device and consume VRAM before replay vLLM starts. Preserve parent visibility.
    runtime_env_vars = {
        "REPLAY_EMBEDDING_GPU": os.environ.get("REPLAY_EMBEDDING_GPU", "0"),
        "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "1",
    }
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        runtime_env_vars["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]
    if os.environ.get("OPSDM_PASS_ENABLE_THINKING") is not None:
        runtime_env_vars["OPSDM_PASS_ENABLE_THINKING"] = os.environ["OPSDM_PASS_ENABLE_THINKING"]

    task_runner_class = ray.remote(
        num_cpus=1,
        runtime_env={"env_vars": runtime_env_vars},
    )(OPSDMTaskRunner)
    runner = task_runner_class.remote()
    ray.get(runner.run.remote(config))


class OPSDMTaskRunner:
    def add_worker(self, config):
        from verl.single_controller.ray import RayWorkerGroup
        from verl.trainer.ppo.ray_trainer import Role
        from opsdm.opsdm_worker import OPSDMWorker

        mapping = {Role.ActorRollout: "global_pool", Role.ActorRolloutRef: "global_pool"}
        role_worker_mapping = {
            Role.ActorRollout: ray.remote(OPSDMWorker),
            Role.ActorRolloutRef: ray.remote(OPSDMWorker),
        }
        return RayWorkerGroup, role_worker_mapping, mapping

    def run(self, config):
        from verl.utils.fs import copy_to_local
        from opsdm.dataset_util import create_rl_dataset
        from verl.utils.dataset.rl_dataset import collate_fn as rl_collate_fn
        from verl.trainer.ppo.ray_trainer import ResourcePoolManager
        from verl.single_controller.ray import RayWorkerGroup
        from opsdm.opsdm_trainer import OPSDMTrainer

        logger.info("OPSDMTaskRunner on %s PID %d", socket.gethostname(), os.getpid())

        ray_worker_group_cls, role_worker_mapping, mapping = self.add_worker(config)
        resource_pool_manager = ResourcePoolManager(
            resource_pool_spec={"global_pool": [config.trainer.n_gpus_per_node] * config.trainer.nnodes},
            mapping=mapping,
        )

        local_path = copy_to_local(
            config.actor_rollout_ref.model.path,
            use_shm=config.actor_rollout_ref.model.get("use_shm", False),
        )
        from verl.utils import hf_processor, hf_tokenizer

        tokenizer = hf_tokenizer(local_path, trust_remote_code=config.data.get("trust_remote_code", False))
        processor = hf_processor(local_path, trust_remote_code=config.data.get("trust_remote_code", False), use_fast=True)

        from opsdm.opsdm_trainer import drop_enable_thinking_if_unsupported

        drop_enable_thinking_if_unsupported(config, tokenizer)

        train_dataset = create_rl_dataset(
            config.data.train_files, config.data, tokenizer, processor, is_train=True,
        )
        val_dataset = None
        if configured_val_files(config.data):
            val_dataset = create_rl_dataset(
                config.data.val_files, config.data, tokenizer, processor, is_train=False,
            )
        else:
            logger.info("No val_files configured; skipping validation dataset (OPSDM train-only).")

        trainer = OPSDMTrainer(
            config=config,
            tokenizer=tokenizer,
            processor=processor,
            role_worker_mapping=role_worker_mapping,
            resource_pool_manager=resource_pool_manager,
            ray_worker_group_cls=ray_worker_group_cls,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            collate_fn=rl_collate_fn,
        )
        trainer.init_workers()
        trainer.fit()


if __name__ == "__main__":
    main()
