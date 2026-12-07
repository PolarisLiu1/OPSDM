"""Sync FSDP actor weights to colocated vLLM via verl 0.7 AgentLoopManager."""


class AgentLoopRolloutSync:
    """Adapter for OPSDM trainers (legacy name: checkpoint_manager).

    verl 0.7 ``RayPPOTrainer`` does not expose ``checkpoint_manager`` on the
    driver; hybrid rollout uses ``AgentLoopManager.sleep()`` / ``wake_up()``.
    """

    def __init__(self, async_rollout_manager):
        self._mgr = async_rollout_manager

    def sleep_replicas(self):
        self._mgr.sleep()

    def update_weights(self):
        self._mgr.wake_up()
