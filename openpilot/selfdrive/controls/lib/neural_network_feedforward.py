import json
import os

import numpy as np

# Twilsonco's Neural Network Feedforward (NNFF) model loader.
# Ported from FrogPilot (frogpilot/controls/lib/neural_network_feedforward.py)
# for openpilot 1.0. The model maps [v_ego, lateral_accel, lateral_jerk, roll,
# past/future lateral accel and roll] -> steering torque, replacing both the
# linear feedforward and the lateral-accel-space PID error with a learned,
# torque-space response. See latcontrol_torque.py for how it is used.

ACTIVATION_FUNCTION_NAMES = {"σ": "sigmoid"}

NNFF_MODELS_PATH = os.path.join(os.path.dirname(__file__), "nnff_models")


class FluxModel:
  def __init__(self, params_file):
    with open(params_file) as f:
      params = json.load(f)

    self.input_size = params["input_size"]
    self.input_mean = np.array(params["input_mean"], dtype=np.float32).T
    self.input_std = np.array(params["input_std"], dtype=np.float32).T

    self.layers = []
    for layer_params in params["layers"]:
      bias_array = np.array(layer_params[next(key for key in layer_params.keys() if key.endswith("_b"))], dtype=np.float32).T
      weight_array = np.array(layer_params[next(key for key in layer_params.keys() if key.endswith("_W"))], dtype=np.float32).T

      activation = layer_params["activation"]
      for name, replacement in ACTIVATION_FUNCTION_NAMES.items():
        activation = activation.replace(name, replacement)

      self.layers.append((weight_array, bias_array, activation))

    self.validate_layers()
    self.friction_override = self.evaluate([[10.0, 0.0, 0.2]])[0] < 0.1

  @staticmethod
  def identity(x):
    return x

  @staticmethod
  def sigmoid(x):
    return 1 / (1 + np.exp(-x))

  def evaluate(self, input_arrays):
    padded_input_arrays = []
    for input_array in input_arrays:
      if len(input_array) != self.input_size:
        if len(input_array) >= 2:
          input_array = input_array + [0] * (self.input_size - len(input_array))
        else:
          raise ValueError(f"Input length {len(input_array)} must be 2 or greater")
      padded_input_arrays.append(input_array)

    output = self.forward((np.array(padded_input_arrays, dtype=np.float32) - self.input_mean) / self.input_std)
    return output[:, 0].tolist()

  def forward(self, x):
    for weights, bias, activation in self.layers:
      x = getattr(self, activation)(x @ weights + bias)
    return x

  def validate_layers(self):
    for _, _, activation in self.layers:
      if not hasattr(self, activation):
        raise ValueError(f"Unknown activation function: {activation}")


def load_nnff_model(CP):
  """Pick an NNFF model for this car, preferring an EPS-firmware-specific one."""
  eps_fw = next((fw.fwVersion for fw in CP.carFw if fw.ecu == "eps"), "")
  candidates = []
  if "8965B47070" in str(eps_fw):
    candidates.append("TOYOTA_PRIUS_2017_8965B47070")
  candidates.append(str(CP.carFingerprint))
  for name in candidates:
    path = os.path.join(NNFF_MODELS_PATH, f"{name}.json")
    if os.path.exists(path):
      return FluxModel(path)
  return None


def get_predicted_lateral_jerk(lat_accels, t_diffs):
  return (np.diff(lat_accels) / t_diffs).tolist()


def get_lookahead_value(future_values, current_value):
  if not future_values:
    return current_value
  if any(np.sign(value) != np.sign(current_value) for value in future_values):
    return 0.0
  return min(future_values + [current_value], key=abs)
