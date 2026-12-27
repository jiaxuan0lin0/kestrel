"""The constructed Kestrel configuration trains with the 11-30 sensing set (Codex review of 9152564d2, item 4): the
generic training sensors first, then no tracking loss - moving disable_object_outages above configure_training_sensors
would restore the 0 - 0.2 / s gap rate while every generic sensor test still passes."""
from manipulation.tasks.kestrel.task.env_cfg import KestrelEnvCfg


def test_the_stage_trains_without_tracking_loss_with_the_30_hz_frames_dropout_and_delays():
    sensors = KestrelEnvCfg().actions.sensors
    assert tuple(sensors.object_outage_rate_per_s) == (0.0, 0.0)
    assert tuple(sensors.object_frame_period_ticks) == (8, 8)
    assert sensors.object_frame_dropout == 0.025
    assert tuple(sensors.object_pose_delay_ticks) == (0, 36)
    assert sensors.object_pose_delay_jitter_ticks == 4
