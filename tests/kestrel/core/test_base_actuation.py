from __future__ import annotations

import copy
import math

import pytest

from manipulation.robots import FLOATING_H22_CFG
from manipulation.tasks.kestrel.core.checkpoint.schema import (
    IncompatibleCheckpoint,
)
from manipulation.tasks.kestrel.core.checkpoint.shared_contract import (
    base_actuation_contract,
)
from manipulation.tasks.kestrel.core.checkpoint.store import require_equal
from manipulation.tasks.kestrel.core.constants import POLICY_FREQUENCY_HZ
from manipulation.tasks.kestrel.core.env_cfg import TabletopHandEnvCfg
from manipulation.tasks.kestrel.core.mdp.random_open_hand import (
    VIRTUAL_ROTATION_LIMIT_RAD,
)


def _assert_speeds(entry):
    """0.4 m/s and 1.2 rad/s at any control rate: the step limits are the speeds times the control step."""
    assert entry['control_dt_s'] == pytest.approx(1.0 / POLICY_FREQUENCY_HZ)
    assert entry['translation_speed_m_s'] == pytest.approx(0.4) and entry['rotation_speed_rad_s'] == pytest.approx(1.2)
    assert entry['translation_step_m'] == pytest.approx(0.4 / POLICY_FREQUENCY_HZ)
    assert entry['rotation_step_rad'] == pytest.approx(1.2 / POLICY_FREQUENCY_HZ)


def test_the_configured_control_step_is_the_policy_rate_and_the_action_term_refuses_another():
    from manipulation.tasks.kestrel.core.constants import DECIMATION, PHYSICS_FREQUENCY_HZ
    from manipulation.tasks.kestrel.core.control.actions import validate_base_control_step

    cfg = TabletopHandEnvCfg()
    _assert_speeds(base_actuation_contract(cfg))
    # The environment's control step (physics dt x decimation) is the configured one; another is refused, so the
    # contract never records a step the controller does not use.
    validate_base_control_step(cfg.actions.base.controller, cfg.sim.dt * cfg.decimation)
    assert cfg.decimation == DECIMATION == 4 and cfg.sim.dt == pytest.approx(1.0 / PHYSICS_FREQUENCY_HZ)
    with pytest.raises(ValueError, match="control_dt"):
        validate_base_control_step(cfg.actions.base.controller, 0.05)


def test_the_base_actuation_entry_is_validated():
    entry = base_actuation_contract(TabletopHandEnvCfg())
    require_equal(copy.deepcopy(entry), entry, {}, what='contract')
    rotation = entry['rotation']
    pivot = {**entry, 'kind': 'different_pivot_map', 'object_pivot': {'frame': 'different'}}
    for bad in (pivot, {**entry, 'kind': 'other'}, {**entry, 'rotation_step_rad': -0.06}, {**entry, 'control_dt_s': 0.05},
                {**entry, 'extra': 1}, {key: value for key, value in entry.items() if key != 'translation'}, {**entry, 'rotation': {**rotation, 'stiffness': float('nan')}}, {**entry, 'rotation': {**rotation, 'damping': True}}, {**entry, 'rotation': {key: value for key, value in rotation.items() if key != 'armature'}}):
        with pytest.raises(IncompatibleCheckpoint, match='differs'):
            require_equal(bad, entry, {}, what='contract')


