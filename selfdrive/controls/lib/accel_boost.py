import numpy as np
from cereal import log
from openpilot.common.constants import CV
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import DT_MDL

PLAN_GATE = [-0.5, 1.0]  # m/s the plan runs ahead of holding the current speed: no boost at 0.5 behind, full boost at 1 ahead


def get_accel_boost(personality=log.LongitudinalPersonality.standard):
  # extra accel on top of the model's in m/s^2, and the extra fraction of the model's accel when speeding up
  if personality==log.LongitudinalPersonality.relaxed:
    return 0.0, 0.0
  elif personality==log.LongitudinalPersonality.standard:
    return 0.15, 0.1
  elif personality==log.LongitudinalPersonality.aggressive:
    return 0.3, 0.2
  else:
    raise NotImplementedError("Longitudinal personality not supported")


class AccelBoost:
  def __init__(self, dt=DT_MDL):
    self.dt = dt
    self.plan_ahead_filter = FirstOrderFilter(0.0, 0.3, dt, initialized=False)  # smooths 1-3 frame blips in the plan
    self.bias_filter = FirstOrderFilter(0.0, 1.0, dt)  # the bias drops at once when the plan slows and comes back over ~1 s
    self._reset_no_lead_boost()

  def reset(self):
    self.plan_ahead_filter.initialized = False
    self.bias_filter.x = 0.0
    self._reset_no_lead_boost()

  def _reset_no_lead_boost(self):
    self.no_lead_since_ns = 0
    self.no_lead_last_frame_ns = 0
    self.no_lead_extra_accel = 0.0

  def update(self, sm, output_a_target_e2e, curve_offset, *, allow_no_lead_boost=False, cruise_gap_kph=0.0, accel_limit=0.0):
    personality = sm['selfdriveState'].personality
    bias, gain = get_accel_boost(personality)
    pos = sm['modelV2'].position
    # m/s the plan's average speed over the next 10 s (distance / time) runs ahead of the current speed
    plan_ahead = pos.x[-1] / pos.t[-1] - max(sm['carState'].vEgo, 1.0) if len(pos.x) else PLAN_GATE[0]
    self.plan_ahead_filter.update(plan_ahead)
    gate = np.interp(self.plan_ahead_filter.x, PLAN_GATE, [0.0, 1.0]) if curve_offset == 0.0 else 0.0  # clear road ahead, none while slowing for a curve
    self.bias_filter.x = min(self.bias_filter.x, bias * gate)  # drop at once when a slowdown shows up in the plan
    self.bias_filter.update(bias * gate)  # come back slowly once it clears

    gas_boost = gate * gain * max(output_a_target_e2e, 0.0)  # boost gas only while the road ahead is clear, braking is left to the model
    base_accel = output_a_target_e2e + gas_boost + self.bias_filter.x

    supports_no_lead_boost = personality in (log.LongitudinalPersonality.standard, log.LongitudinalPersonality.aggressive)
    if not allow_no_lead_boost or not supports_no_lead_boost or curve_offset != 0.0:
      self._reset_no_lead_boost()
      return base_accel

    model_time_ns = sm.logMonoTime['modelV2']
    frame_gap_ns = model_time_ns - self.no_lead_last_frame_ns
    if self.no_lead_last_frame_ns == 0 or not 0 < frame_gap_ns <= 200_000_000:
      self._reset_no_lead_boost()
      self.no_lead_since_ns = model_time_ns
    self.no_lead_last_frame_ns = model_time_ns

    # Keep the experimental correction within the replay's speed bounds.
    v_ego_kph = sm['carState'].vEgo * CV.MS_TO_KPH
    if not (model_time_ns - self.no_lead_since_ns >= 2_000_000_000 and
            65.0 <= v_ego_kph <= 95.0 and cruise_gap_kph >= 5.0 and gate > 0.2 and
            output_a_target_e2e > 0.01 and 0.0 < base_accel < 0.35 and base_accel < accel_limit):
      self.no_lead_extra_accel = 0.0
      return base_accel

    cruise_gap_scale = np.interp(cruise_gap_kph, [5.0, 10.0], [0.0, 1.0])
    weak_accel_scale = np.interp(base_accel, [0.20, 0.35], [1.0, 0.0])
    plan_scale = np.interp(gate, [0.2, 0.5], [0.0, 1.0])
    desired_extra = 0.10 * cruise_gap_scale * weak_accel_scale * plan_scale
    dt = min(frame_gap_ns * 1e-9, 2.0 * self.dt)
    self.no_lead_extra_accel = min(desired_extra, accel_limit - base_accel, self.no_lead_extra_accel + 0.05 * dt)
    return base_accel + self.no_lead_extra_accel
