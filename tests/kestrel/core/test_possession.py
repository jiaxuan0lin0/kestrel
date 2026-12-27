from __future__ import annotations

from manipulation.tasks.kestrel.core.checkpoint.store import require_equal


def _roundtrip_shared(shared, stage='contact_sapg'):
    import io

    from manipulation.tasks.kestrel.core.checkpoint import schema, store
    actor = {'weight': torch.tensor([0.25, -0.75])}
    contract = {'shared': shared, 'stage': {}, 'training': {}}
    state = {'target_sampler': {}}
    payload = store.payload({'actor_state_dict': actor, 'critic_state_dict': {}, 'optimizer_state_dict': {}}, 7, stage, contract, state, [], None)
    stream = io.BytesIO()
    torch.save(payload, stream)
    stream.seek(0)
    restored = torch.load(stream, weights_only=True)
    header = schema.read_header(restored)
    require_equal(header.contract, contract, {}, what='fresh shared contract')
    assert header.stage == stage and restored['iter'] == 7
    torch.testing.assert_close(restored['actor_state_dict']['weight'], actor['weight'], rtol=0, atol=0)
import pytest
import torch

from manipulation.tasks.kestrel.core.constants import HAND_TABLE_ALLOWANCE_N
from manipulation.tasks.kestrel.core.scene.scene_cfg import (
    HAND_OBJECT_TABLE_CONTACT_SENSOR_NAMES,
)
from manipulation.tasks.kestrel.core.sensing.possession import (
    possession_contacts,
    possession_finger_forces,
    possession_finger_index,
)
from manipulation.tasks.kestrel.core.sensing.safety import (
    ContactSafetyState,
    table_contact_cost_rate,
)
from manipulation.tasks.kestrel.core.task_state.tracker import TaskStateCfg

NAMES = list(HAND_OBJECT_TABLE_CONTACT_SENSOR_NAMES)


def _finger_forces(rows):
    """Per-finger Object loads (N, 5) through the real sensor map, from {sensor name: force} rows."""
    mapping = possession_finger_index(NAMES)
    columns = [column for column, finger in enumerate(mapping) if finger >= 0]
    forces = torch.zeros(len(rows), len(NAMES))
    for row, loads in enumerate(rows):
        for name, value in loads.items():
            forces[row, NAMES.index(name)] = value
    return possession_finger_forces(forces, torch.tensor(columns), torch.tensor([mapping[c] for c in columns]))

def test_any_two_distinct_fingers_on_any_surface_hold_the_object():
    touching, possession = possession_contacts(_finger_forces([{'index_object_contact': 0.1, 'middle_object_contact': 0.1}, {'thumb_pp_object_contact': 0.2, 'ring_mp_object_contact': 0.3}, {'pinky_mc_object_contact': 0.15, 'index_mcp_vl_object_contact': 0.15}, {'index_pp_object_contact': 0.06, 'index_object_contact': 0.06}, {'palm_object_contact': 30.0, 'thumb_distal_object_contact': 0.5}, {'thumb_object_contact': 0.09, 'pinky_object_contact': 1.0}]), force_threshold_n=0.1)
    assert possession.tolist() == [True, True, True, False, False, False]
    assert touching[0].tolist() == [False, True, True, False, False]
    assert touching[3].tolist() == [False, True, False, False, False]

@pytest.mark.parametrize('names', [('palm_object_contact', 'wrist_object_contact'), ('palm_object_contact', 'thumb_object_contact', 'index_object_contact')])
def test_possession_map_rejects_unassigned_sensors_and_missing_fingers(names):
    with pytest.raises(ValueError):
        possession_finger_index(names)

def test_hand_table_contact_counts_above_five_newtons_summed_over_the_hand():
    kwargs = dict(detection_force_n=HAND_TABLE_ALLOWANCE_N, duration_cost_rate=0.1, excess_force_cost_rate=0.05, maximum_cost_rate=3.0)
    below = torch.tensor([[2.5, 2.45, 0.0]])
    above = torch.tensor([[2.5, 1.3, 1.3]])
    assert table_contact_cost_rate(below, **kwargs).item() == 0.0
    assert table_contact_cost_rate(above, **kwargs).item() == pytest.approx(0.1 + 0.05 * 0.1)
    cfg = TaskStateCfg()
    safety = ContactSafetyState(2, 'cpu', physics_dt=1 / 240, hand_table_allowance_n=cfg.hand_table_allowance_n, hand_table_duration_cost_rate=cfg.hand_table_duration_cost_rate, hand_table_excess_force_cost_rate=cfg.hand_table_excess_force_cost_rate, hand_table_max_cost_rate=cfg.hand_table_max_cost_rate, hand_table_sustained_limit_n=cfg.hand_table_sustained_limit_n, sustained_limit_window_steps=5, hand_table_instant_limit_n=cfg.hand_table_instant_limit_n, hand_object_instant_limit_n=cfg.hand_object_instant_limit_n)
    safety.update(torch.cat((below, above)), torch.zeros(2, 3))
    assert safety.current_table_contacting.tolist() == [False, True]


def test_shared_contract_storage_round_trip():
    _roundtrip_shared({"supplemental": {"value": 1}})
