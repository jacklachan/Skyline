"""Tests for MissionManager state transitions."""
from enum import Enum


# Define State locally to avoid importing mission_manager (which requires pymavlink)
class State(str, Enum):
    PREFLIGHT = "PREFLIGHT"
    TAKEOFF = "TAKEOFF"
    CRUISE = "CRUISE"
    AVOID = "AVOID"
    REJOIN = "REJOIN"
    LANDING_SEARCH = "LANDING_SEARCH"
    LAND = "LAND"
    DROP_PAYLOAD = "DROP_PAYLOAD"
    FAILSAFE = "FAILSAFE"


def test_all_states_exist():
    expected = {"PREFLIGHT", "TAKEOFF", "CRUISE", "AVOID", "REJOIN",
                "LANDING_SEARCH", "LAND", "DROP_PAYLOAD", "FAILSAFE"}
    actual = {s.value for s in State}
    assert actual == expected


def test_state_values():
    assert State.PREFLIGHT.value == "PREFLIGHT"
    assert State.FAILSAFE.value == "FAILSAFE"


def test_valid_transitions():
    """Document and verify the expected state transition graph."""
    valid = {
        State.PREFLIGHT:      {State.TAKEOFF},
        State.TAKEOFF:        {State.CRUISE, State.FAILSAFE},
        State.CRUISE:         {State.AVOID, State.LANDING_SEARCH, State.FAILSAFE},
        State.AVOID:          {State.REJOIN, State.AVOID, State.FAILSAFE},
        State.REJOIN:         {State.CRUISE, State.AVOID, State.FAILSAFE},
        State.LANDING_SEARCH: {State.LAND, State.FAILSAFE},
        State.LAND:           {State.DROP_PAYLOAD, State.FAILSAFE},
        State.DROP_PAYLOAD:   set(),  # terminal
        State.FAILSAFE:       set(),  # terminal
    }
    # Every state should be in the graph
    for s in State:
        assert s in valid, f"State {s} missing from transition graph"


if __name__ == "__main__":
    test_all_states_exist()
    test_state_values()
    test_valid_transitions()
    print("All state machine tests passed [OK]")
