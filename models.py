"""
Data models for the BroadbandCare Environment.

The BroadbandCare environment simulates real fiber ISP customer support calls.
An AI agent learns to handle 3 escalating scenarios:
  - Task 1 (Easy):   change_mobile_number
  - Task 2 (Medium): recharge_not_working
  - Task 3 (Hard):   no_internet_angry

Action space:
  The agent sends a structured action with an action_type (one of a fixed set of
  support verbs) and an optional payload dict for parameters.

Observation space:
  The environment returns the customer's reply, system feedback, mood/patience
  state, current task phase, and a list of valid next actions.
"""

from typing import Any, Dict, List

from openenv.core.env_server.types import Action, Observation
from pydantic import Field

# ---------------------------------------------------------------------------
# All valid action verbs across all tasks
# ---------------------------------------------------------------------------
VALID_ACTION_TYPES = [
    # Universal
    "greet",
    "close_ticket",
    # Identity & account
    "ask_account_id",
    "verify_identity",
    # Mobile number update (Task 1)
    "ask_new_mobile",
    "confirm_update",
    "update_system",
    # Recharge issue (Task 2)
    "show_empathy",
    "ask_transaction_id",
    "verify_payment",
    "activate_service",
    "confirm_resolution",
    # No-internet / angry (Task 3)
    "de_escalate",
    "ask_symptom_details",
    "check_line_status",
    "remote_fix",
    "schedule_technician",
    "confirm_fix",
]


class BroadbandcareAction(Action):
    """
    Action for the BroadbandCare environment.

    The agent picks an action_type from the allowed set and supplies an
    optional payload with any required parameters (e.g. account/transaction IDs
    captured from the conversation).

    Examples
    --------
    >>> BroadbandcareAction(action_type="greet")
    >>> BroadbandcareAction(action_type="ask_account_id")
    >>> BroadbandcareAction(action_type="verify_identity",
    ...                     payload={"account_id": "ACC123", "dob": "1990-05-01"})
    >>> BroadbandcareAction(action_type="update_system",
    ...                     payload={"account_id": "ACC123", "new_mobile": "9876543210"})
    """

    action_type: str = Field(
        ...,
        description=(
            "The support action verb. Must be one of: " + ", ".join(VALID_ACTION_TYPES)
        ),
    )
    payload: Dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Optional parameters for the action. "
            "E.g. {'account_id': 'ACC123', 'new_mobile': '9876543210'}"
        ),
    )


class BroadbandcareObservation(Observation):
    """
    Observation returned after each step in the BroadbandCare environment.

    Fields
    ------
    customer_message : str
        What the simulated customer said in response to the agent's action.
    system_feedback : str
        Feedback from the mock ISP backend system (empty string if the action
        did not query the backend).
    customer_mood : str
        Current emotional state of the customer.
        One of: "cooperative", "neutral", "angry", "hung_up".
    customer_patience : int
        Number of patience points remaining (0–3).
        Episode ends with a penalty if this reaches 0.
    task_phase : str
        Name of the current task phase / state-machine node.
    valid_next_actions : List[str]
        Hint list of legal next action_types the agent may take.
        An agent using this list strictly will learn procedure faster.
    episode_score : float
        Cumulative normalised score so far in [0.0, 1.0].
    step_count : int
        Number of steps taken so far in this episode.
    """

    customer_message: str = Field(
        default="",
        description="What the simulated customer said.",
    )
    system_feedback: str = Field(
        default="",
        description="ISP backend system response (empty if no backend query was made).",
    )
    customer_mood: str = Field(
        default="neutral",
        description="Customer emotional state: cooperative | neutral | angry | hung_up",
    )
    customer_patience: int = Field(
        default=3,
        description="Remaining patience points (0–3). Episode ends early at 0.",
    )
    task_phase: str = Field(
        default="start",
        description="Current task/state-machine phase name.",
    )
    valid_next_actions: List[str] = Field(
        default_factory=list,
        description="Legal next action_types for the agent to choose from.",
    )
    episode_score: float = Field(
        default=0.0,
        description="Cumulative normalised score in [0.0, 1.0].",
    )
    step_count: int = Field(
        default=0,
        description="Steps taken so far in this episode.",
    )
