from env import BroadbandSupportEnv


def test_all_correct_trajectory_gets_positive_terminal_bonus() -> None:
    env = BroadbandSupportEnv(max_steps=8, seed=7)
    env.reset(case_idx=0)

    trajectory = [
        "run_speed_test",
        "get_ping_stats",
        "change_dns_settings",
        "resolve_ticket",
    ]
    rewards = []
    done = False
    for tool in trajectory:
        _, reward, done, _ = env.step({"tool": tool, "args": {}})
        rewards.append(reward)

    assert done is True
    assert rewards[-1] >= 3.0
    assert env.state["resolved"] is True


def test_premature_resolve_is_penalized() -> None:
    env = BroadbandSupportEnv(max_steps=8, seed=7)
    env.reset(case_idx=0)

    _, reward, done, _ = env.step({"tool": "resolve_ticket", "args": {}})

    assert done is True
    assert reward < 0
    assert env.state["resolved"] is False


def test_repeated_irrelevant_tools_reduce_reward() -> None:
    env = BroadbandSupportEnv(max_steps=8, seed=7)
    env.reset(case_idx=0)

    rewards = []
    for _ in range(3):
        _, reward, done, _ = env.step({"tool": "get_user_broadband_location", "args": {}})
        rewards.append(reward)
        assert done is False

    assert all(r < 0 for r in rewards)


def test_episode_truncates_at_max_steps() -> None:
    env = BroadbandSupportEnv(max_steps=3, seed=7)
    env.reset(case_idx=0)

    env.step({"tool": "get_user_broadband_location", "args": {}})
    env.step({"tool": "get_user_broadband_location", "args": {}})
    _, _, done, _ = env.step({"tool": "get_user_broadband_location", "args": {}})

    assert done is True
