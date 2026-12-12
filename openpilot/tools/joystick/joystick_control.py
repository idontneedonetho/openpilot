#!/usr/bin/env python3
import sys
import argparse
import threading
import numpy as np
from inputs import UnpluggedError, get_gamepad

from openpilot.cereal import messaging
from openpilot.common.params import Params
from openpilot.common.realtime import Ratekeeper
from openpilot.common.hardware import HARDWARE, PC
from openpilot.tools.lib.kbhit import KBHit

EXPO = 0.4


class Keyboard:
  def __init__(self):
    self.kb = KBHit()
    self.axis_increment = 0.05  # 5% of full actuation each key press
    self.axes_map = {'w': 'gb', 's': 'gb',
                     'a': 'steer', 'd': 'steer'}
    self.axes_values = {'gb': 0., 'steer': 0.}
    self.axes_order = ['gb', 'steer']
    self.steer_axis = 'steer'
    self.cancel = False

  @property
  def long_value(self):
    return self.axes_values['gb']

  def update(self):
    key = self.kb.getch().lower()
    self.cancel = False
    if key == 'r':
      self.axes_values = dict.fromkeys(self.axes_values, 0.)
    elif key == 'c':
      self.cancel = True
    elif key in self.axes_map:
      axis = self.axes_map[key]
      incr = self.axis_increment if key in ['w', 'a'] else -self.axis_increment
      self.axes_values[axis] = float(np.clip(self.axes_values[axis] + incr, -1, 1))
    else:
      return False
    return True


class Joystick:
  def __init__(self):
    # GTA V driving scheme: left stick = steer, left trigger = brake, right trigger = accel
    self.cancel_button = 'BTN_NORTH'  # BTN_NORTH=X/triangle
    if HARDWARE.get_device_type() == 'pc':
      steer_axis = 'ABS_X'   # left stick horizontal
      accel_axis = 'ABS_RZ'  # right trigger
      brake_axis = 'ABS_BRAKE'  # left trigger
    else:
      steer_axis = 'ABS_X'   # left stick horizontal (Xbox/PS via inputs library)
      accel_axis = 'ABS_RZ'  # right trigger
      brake_axis = 'ABS_BRAKE'  # left trigger

    self.min_axis_value = {steer_axis: -255., accel_axis: 0., brake_axis: 0.}
    self.max_axis_value = {steer_axis: 255., accel_axis: 255., brake_axis: 255.}
    self.axes_values = {steer_axis: 0., accel_axis: 0., brake_axis: 0.}
    self.accel_axis = accel_axis
    self.brake_axis = brake_axis
    self.steer_axis = steer_axis
    self.axes_order = ['long', 'steer']  # joystickd expects [longitudinal, lateral]
    self.long_value = 0.0  # combined brake/gas, -1..1
    self.cancel = False

  def update(self):
    try:
      event = get_gamepad()[0]
    except (OSError, UnpluggedError):
      self.axes_values = dict.fromkeys(self.axes_values, 0.)
      self.long_value = 0.0
      return False

    event_code = event.code
    event_state = event.state

    if event_code == self.cancel_button:
      if event_state == 1:
        self.cancel = True
      elif event_state == 0:
        self.cancel = False
    elif event_code == self.steer_axis:
      # steering stick: bipolar, centered at rest; auto-calibrate range
      self.max_axis_value[event_code] = max(event_state, self.max_axis_value[event_code])
      self.min_axis_value[event_code] = min(event_state, self.min_axis_value[event_code])
      norm = -float(np.interp(event_state,
                              [self.min_axis_value[event_code], self.max_axis_value[event_code]],
                              [-1., 1.]))
      norm = norm if abs(norm) > 0.03 else 0.  # 3% deadzone at center
      self.axes_values[event_code] = EXPO * norm ** 3 + (1 - EXPO) * norm
    elif event_code in (self.accel_axis, self.brake_axis):
      # triggers: unipolar, released=0, fully pulled=max; no inversion, no deadzone
      lo = min(self.min_axis_value[event_code], 255.)
      hi = max(self.max_axis_value[event_code], 256.)
      val = float(np.clip((event_state - lo) / max(hi - lo, 1), 0., 1.))
      self.axes_values[event_code] = val
      gas = val if event_code == self.accel_axis else 0.
      brake = val if event_code == self.brake_axis else 0.
      self.long_value = float(np.clip(gas - brake, -1, 1))
    else:
      return False
    return True


def send_thread(joystick):
  pm = messaging.PubMaster(['testJoystick'])

  rk = Ratekeeper(100, print_delay_threshold=None)

  while True:
    if rk.frame % 20 == 0:
      print('\n' + ', '.join(f'{name}: {round(v, 3)}' for name, v in joystick.axes_values.items()))

    joystick_msg = messaging.new_message('testJoystick')
    joystick_msg.valid = True
    # joystickd reads axes[0]=longitudinal, axes[1]=lateral
    joystick_msg.testJoystick.axes = [joystick.long_value, joystick.axes_values[joystick.steer_axis]]

    pm.send('testJoystick', joystick_msg)

    rk.keep_time()


def joystick_control_thread(joystick):
  Params().put_bool('JoystickDebugMode', True, block=True)
  threading.Thread(target=send_thread, args=(joystick,), daemon=True).start()
  while True:
    joystick.update()


def main():
  joystick_control_thread(Joystick())


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description='Publishes events from your joystick to control your car.\n' +
                                               'GTA V driving scheme: left stick steers, left trigger brakes,\n' +
                                               'right trigger accelerates, X/triangle cancels.\n' +
                                               'Enable "joystick debug mode" in settings first; the manager\n' +
                                               'hot-swaps controlsd for joystickd automatically.',
                                   formatter_class=argparse.ArgumentDefaultsHelpFormatter)
  parser.add_argument('--keyboard', action='store_true', help='Use your keyboard instead of a joystick')
  args = parser.parse_args()

  if not PC and not Params().get_bool("IsOffroad"):
    print("The car must be off before running joystick_control.")
    sys.exit()

  print()
  if args.keyboard:
    print('Gas/brake control: `W` and `S` keys')
    print('Steering control: `A` and `D` keys')
    print('Buttons')
    print('- `R`: Resets axes')
    print('- `C`: Cancel cruise control')
  else:
    print('Using joystick, make sure to run openpilot/system/webrtc/bridge.py if running over the network!')
    print('If not running on a comma device, the mapping may need to be adjusted.')

  joystick = Keyboard() if args.keyboard else Joystick()
  joystick_control_thread(joystick)
