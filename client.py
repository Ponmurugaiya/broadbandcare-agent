"""BroadbandCare Environment Client."""

from typing import Dict

from openenv.core import EnvClient
from openenv.core.client_types import StepResult
from openenv.core.env_server.types import State

from .models import BroadbandcareAction, BroadbandcareObservation


class BroadbandcareEnv(
    EnvClient[BroadbandcareAction, BroadbandcareObservation, State]
):
    """
    Client for the BroadbandCare Environment.

    Maintains a persistent WebSocket connection to the environment server.
    Each client instance has its own isolated environment session.

    Quick start (sync):
        with BroadbandcareEnv(base_url="http://localhost:8000").sync() as env:
            obs = env.reset()
            print(obs.customer_message)
            result = env.step(BroadbandcareAction(action_type="greet"))
            print(result.observation.customer_message)

    Quick start (async):
        async with BroadbandcareEnv(base_url="http://localhost:8000") as env:
            obs = await env.reset()
            result = await env.step(BroadbandcareAction(action_type="greet"))

    Docker launch:
        env = BroadbandcareEnv.from_docker_image("broadbandcare-env:latest")
        try:
            obs = env.reset()
        finally:
            env.close()
    """

    def _step_payload(self, action: BroadbandcareAction) -> Dict:
        """Convert BroadbandcareAction to JSON payload."""
        return {
            "action_type": action.action_type,
            "payload": action.payload,
        }

    def _parse_result(self, payload: Dict) -> StepResult[BroadbandcareObservation]:
        """Parse server JSON response into a typed StepResult."""
        obs_data = payload.get("observation", {})
        observation = BroadbandcareObservation(
            customer_message=obs_data.get("customer_message", ""),
            system_feedback=obs_data.get("system_feedback", ""),
            customer_mood=obs_data.get("customer_mood", "neutral"),
            customer_patience=obs_data.get("customer_patience", 3),
            task_phase=obs_data.get("task_phase", "start"),
            valid_next_actions=obs_data.get("valid_next_actions", []),
            episode_score=obs_data.get("episode_score", 0.0),
            step_count=obs_data.get("step_count", 0),
            done=payload.get("done", False),
            reward=payload.get("reward", 0.0),
            metadata=obs_data.get("metadata", {}),
        )
        return StepResult(
            observation=observation,
            reward=payload.get("reward", 0.0),
            done=payload.get("done", False),
        )

    def _parse_state(self, payload: Dict) -> State:
        """Parse server state response."""
        return State(
            episode_id=payload.get("episode_id"),
            step_count=payload.get("step_count", 0),
        )
