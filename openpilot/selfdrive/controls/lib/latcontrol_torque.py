import math
import numpy as np
from collections import deque

from openpilot.cereal import log
from opendbc.car.lateral import FRICTION_THRESHOLD, get_friction
from openpilot.common.constants import ACCELERATION_DUE_TO_GRAVITY
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.selfdrive.controls.lib.latcontrol import LatControl
from openpilot.common.params import Params
from openpilot.common.pid import PIDController
from openpilot.selfdrive.controls.lib.neural_network_feedforward import (
  FluxModel, get_lookahead_value, get_predicted_lateral_jerk, load_nnff_model)
from openpilot.selfdrive.modeld.constants import ModelConstants

# At higher speeds (25+mph) we can assume:
# Lateral acceleration achieved by a specific car correlates to
# torque applied to the steering rack. It does not correlate to
# wheel slip, or to speed.

# This controller applies torque to achieve desired lateral
# accelerations. To compensate for the low speed effects the
# proportional gain is increased at low speeds by the PID controller.
# Additionally, there is friction in the steering wheel that needs
# to be overcome to move it at all, this is compensated for too.

KP = 0.8
KI = 0.35

INTERP_SPEEDS = [1, 1.5, 2.0, 3.0, 5, 7.5, 10, 15, 30]
KP_INTERP = [250, 120, 65, 30, 11.5, 5.5, 3.5, 2.0, KP]

LP_FILTER_CUTOFF_HZ = 1.2
JERK_LOOKAHEAD_SECONDS = 0.19
JERK_GAIN = 0.22
LAT_ACCEL_REQUEST_BUFFER_SECONDS = 1.0
CENTER_CHATTER_JERK_DEADZONE_SPEED_BP = [0.0, 8.0, 15.0, 25.0]
CENTER_CHATTER_JERK_DEADZONE_SPEED_V = [0.0, 0.02, 0.08, 0.14]
CENTER_CHATTER_JERK_DEADZONE_LAT_ACCEL_BP = [0.0, 0.24, 0.40]
CENTER_CHATTER_JERK_DEADZONE_LAT_ACCEL_V = [1.0, 1.0, 0.0]
VERSION = 1


def center_chatter_friction_jerk_deadzone(v_ego: float, setpoint: float) -> float:
  speed_deadzone = np.interp(max(v_ego, 0.0), CENTER_CHATTER_JERK_DEADZONE_SPEED_BP,
                             CENTER_CHATTER_JERK_DEADZONE_SPEED_V)
  center_weight = np.interp(abs(setpoint), CENTER_CHATTER_JERK_DEADZONE_LAT_ACCEL_BP,
                            CENTER_CHATTER_JERK_DEADZONE_LAT_ACCEL_V)
  return float(speed_deadzone * center_weight)

class LatControlTorque(LatControl):
  def __init__(self, CP, CI, dt):
    super().__init__(CP, CI, dt)
    self.torque_params = CP.lateralTuning.torque.as_builder()
    self.torque_from_lateral_accel = CI.torque_from_lateral_accel()
    self.lateral_accel_from_torque = CI.lateral_accel_from_torque()
    self.pid = PIDController([INTERP_SPEEDS, KP_INTERP], KI, rate=1/self.dt)
    self.update_limits()
    self.steering_angle_deadzone_deg = self.torque_params.steeringAngleDeadzoneDeg
    self.lat_accel_request_buffer_len = int(LAT_ACCEL_REQUEST_BUFFER_SECONDS / self.dt)
    self.lat_accel_request_buffer = deque([0.] * self.lat_accel_request_buffer_len , maxlen=self.lat_accel_request_buffer_len)
    self.lookahead_frames = int(JERK_LOOKAHEAD_SECONDS / self.dt)
    self.jerk_filter = FirstOrderFilter(0.0, 1 / (2 * np.pi * LP_FILTER_CUTOFF_HZ), self.dt)
    # NNFF (twilsonco): learned feedforward + torque-space error, gated by param.
    # Loads once at startup; toggle requires a controlsd restart to take effect.
    self.nnff_model: FluxModel | None = None
    if Params().get_bool("NNFFEnabled"):
      try:
        self.nnff_model = load_nnff_model(CP)
      except Exception:
        self.nnff_model = None
    self.nnff_loaded = self.nnff_model is not None
    self.nn_future_times = [t + CP.steerActuatorDelay for t in [0.3, 0.6, 1.0, 1.5]]
    self._nn_past_times = [-0.3, -0.2, -0.1]
    self._nn_history_offsets = [int(abs(t) * 100) for t in self._nn_past_times]
    self._nn_desired_deque: deque = deque(maxlen=self._nn_history_offsets[0])
    self._nn_roll_deque: deque = deque(maxlen=self._nn_history_offsets[0])
    self._nn_t_diffs = np.diff(ModelConstants.T_IDXS)

  def reset(self):
    super().reset()
    self._nn_desired_deque.clear()
    self._nn_roll_deque.clear()

  def update_torque_parameters(self, latAccelFactor, latAccelOffset, friction):
    self.torque_params.latAccelFactor = latAccelFactor
    self.torque_params.latAccelOffset = latAccelOffset
    self.torque_params.friction = friction
    self.update_limits()

  def update_limits(self):
    self.pid.set_limits(self.lateral_accel_from_torque(self.steer_max, self.torque_params),
                        self.lateral_accel_from_torque(-self.steer_max, self.torque_params))

  def _nnff_update(self, CS, VM, params, setpoint, measurement, future_desired_lateral_accel, lateral_accel_deadzone, lat_delay, model_data):
    """NNFF (twilsonco) feedforward + torque-space error.

    Returns (ff, error) in lateral-accel space so the existing PID is reused
    (Toyota torque <-> lateral accel is linear via latAccelFactor).
    Returns (None, None) when the model plan is stale; caller keeps linear values.
    """
    if model_data is None or len(model_data.acceleration.y) < ModelConstants.IDX_N or len(model_data.orientation.x) < ModelConstants.IDX_N:
      return None, None

    roll = params.roll
    self._nn_roll_deque.append(roll)
    self._nn_desired_deque.append(future_desired_lateral_accel)

    # Friction-response scaling, as in FrogPilot's NNFF controller.
    lat_accel_friction_factor = 0.7
    lat_jerk_friction_factor = 0.4

    actual_curvature_rate = -VM.calc_curvature(math.radians(CS.steeringRateDeg), CS.vEgo, 0.0)
    actual_lateral_jerk = actual_curvature_rate * CS.vEgo ** 2

    lookahead = np.interp(CS.vEgo, [9.0, 30.0], [1.4, 2.0])
    friction_upper_idx = next((idx for idx, value in enumerate(ModelConstants.T_IDXS) if value > lookahead), ModelConstants.IDX_N)
    predicted_lateral_jerk = get_predicted_lateral_jerk(model_data.acceleration.y, self._nn_t_diffs)
    desired_lateral_jerk = (np.interp(lat_delay, ModelConstants.T_IDXS, model_data.acceleration.y) - future_desired_lateral_accel) / max(lat_delay, 1e-6)
    lookahead_lateral_jerk = get_lookahead_value(predicted_lateral_jerk[5:friction_upper_idx], desired_lateral_jerk)
    if lookahead_lateral_jerk == 0.0:
      actual_lateral_jerk = 0.0
      lat_accel_friction_factor = 1.0

    lateral_jerk_setpoint = lat_jerk_friction_factor * lookahead_lateral_jerk
    lateral_jerk_measurement = lat_jerk_friction_factor * actual_lateral_jerk

    adjusted_future_times = [t + 0.5 * CS.aEgo * (t / max(CS.vEgo, 1.0)) for t in self.nn_future_times]
    past_rolls = [self._nn_roll_deque[min(len(self._nn_roll_deque) - 1, off)] for off in self._nn_history_offsets]
    future_rolls = [np.interp(t, ModelConstants.T_IDXS, model_data.orientation.x) + roll for t in adjusted_future_times]
    past_lateral_accels = [self._nn_desired_deque[min(len(self._nn_desired_deque) - 1, off)] for off in self._nn_history_offsets]
    future_lateral_accels = [np.interp(t, ModelConstants.T_IDXS, model_data.acceleration.y) for t in adjusted_future_times]
    nnff_common = past_rolls + future_rolls

    base_input = [CS.vEgo, roll]
    plan_len = len(past_lateral_accels) + len(future_lateral_accels)
    nnff_setpoint_input = base_input[:1] + [setpoint, lateral_jerk_setpoint] + base_input[1:] + [setpoint] * plan_len + nnff_common
    nnff_measurement_input = base_input[:1] + [measurement, lateral_jerk_measurement] + base_input[1:] + [measurement] * plan_len + nnff_common
    error = setpoint - measurement
    friction_input = lat_accel_friction_factor * error + lat_jerk_friction_factor * lookahead_lateral_jerk
    nn_input = [CS.vEgo, future_desired_lateral_accel, friction_input, roll] + past_lateral_accels + future_lateral_accels + nnff_common

    nn_inputs = [nnff_setpoint_input, nnff_measurement_input, nn_input]
    error_blend = np.interp(abs(future_desired_lateral_accel), [1.0, 2.0], [0.0, 1.0])
    if error_blend > 0.0:
      nn_inputs.append([CS.vEgo, error, lateral_jerk_setpoint - lateral_jerk_measurement, 0.0])

    nn_outputs = self.nnff_model.evaluate(nn_inputs)
    torque_from_setpoint, torque_from_measurement, ff_torque = nn_outputs[:3]
    if error_blend > 0.0:
      torque_from_error = nn_outputs[3]
      if np.sign(setpoint - measurement) == np.sign(torque_from_error):
        blend = torque_from_setpoint - torque_from_measurement
        torque_error = blend * (1.0 - error_blend) + torque_from_error * error_blend
      else:
        torque_error = torque_from_setpoint - torque_from_measurement
    else:
      torque_error = torque_from_setpoint - torque_from_measurement

    if self.nnff_model.friction_override:
      friction_compensation = get_friction(friction_input, lateral_accel_deadzone, FRICTION_THRESHOLD, self.torque_params)
      torque_error += self.torque_from_lateral_accel(friction_compensation, self.torque_params)

    return (self.lateral_accel_from_torque(ff_torque, self.torque_params),
            self.lateral_accel_from_torque(torque_error, self.torque_params))

  def update(self, active, CS, VM, params, steer_limited_by_safety, desired_curvature, curvature_limited, lat_delay, model_data=None):
    pid_log = log.ControlsState.LateralTorqueState.new_message()
    pid_log.version = VERSION
    measured_curvature = -VM.calc_curvature(math.radians(CS.steeringAngleDeg - params.angleOffsetDeg), CS.vEgo, params.roll)
    measurement = measured_curvature * CS.vEgo ** 2
    future_desired_lateral_accel = desired_curvature * CS.vEgo ** 2
    self.lat_accel_request_buffer.append(future_desired_lateral_accel)

    roll_compensation = params.roll * ACCELERATION_DUE_TO_GRAVITY
    curvature_deadzone = abs(VM.calc_curvature(math.radians(self.steering_angle_deadzone_deg), CS.vEgo, 0.0))
    lateral_accel_deadzone = curvature_deadzone * CS.vEgo ** 2

    delay_frames = int(np.clip(lat_delay / self.dt + 1, 1, self.lat_accel_request_buffer_len))
    expected_lateral_accel = self.lat_accel_request_buffer[-delay_frames]
    setpoint = expected_lateral_accel
    error = setpoint - measurement

    lookahead_idx = int(np.clip(-delay_frames + self.lookahead_frames, -self.lat_accel_request_buffer_len+1, -2))
    raw_lateral_jerk = (self.lat_accel_request_buffer[lookahead_idx+1] - self.lat_accel_request_buffer[lookahead_idx-1]) / (2 * self.dt)
    desired_lateral_jerk = self.jerk_filter.update(raw_lateral_jerk)
    gravity_adjusted_future_lateral_accel = future_desired_lateral_accel - roll_compensation
    ff = gravity_adjusted_future_lateral_accel
    # latAccelOffset corrects roll compensation bias from device roll misalignment relative to car roll
    ff -= self.torque_params.latAccelOffset
    jerk_deadzone = center_chatter_friction_jerk_deadzone(CS.vEgo, setpoint)
    friction_jerk = math.copysign(max(abs(desired_lateral_jerk) - jerk_deadzone, 0.0), desired_lateral_jerk)
    ff += get_friction(error + JERK_GAIN * friction_jerk, lateral_accel_deadzone, FRICTION_THRESHOLD, self.torque_params)

    if self.nnff_loaded and active:
      nnff_ff, nnff_error = self._nnff_update(CS, VM, params, setpoint, measurement, future_desired_lateral_accel,
                                              lateral_accel_deadzone, lat_delay, model_data)
      if nnff_ff is not None:
        ff, error = nnff_ff, nnff_error

    if not active:
      output_torque = 0.0
      pid_log.active = False
    else:
      pid_log.error = float(error)

      freeze_integrator = steer_limited_by_safety or CS.steeringPressed or CS.vEgo < 5
      output_lataccel = self.pid.update(pid_log.error, speed=CS.vEgo, feedforward=ff, freeze_integrator=freeze_integrator)
      output_torque = self.torque_from_lateral_accel(output_lataccel, self.torque_params)

      pid_log.active = True
      pid_log.p = float(self.pid.p)
      pid_log.i = float(self.pid.i)
      pid_log.d = float(self.pid.d)
      pid_log.f = float(self.pid.f)
      pid_log.output = float(-output_torque) # TODO: log lat accel?
      pid_log.actualLateralAccel = float(measurement)
      pid_log.desiredLateralAccel = float(setpoint)
      pid_log.desiredLateralJerk = float(desired_lateral_jerk)
      pid_log.saturated = bool(self._check_saturation(self.steer_max - abs(output_torque) < 1e-3, CS, steer_limited_by_safety, curvature_limited))

    # TODO left is positive in this convention
    return -output_torque, 0.0, pid_log
