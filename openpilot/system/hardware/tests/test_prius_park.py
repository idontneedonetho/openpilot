from types import SimpleNamespace
from unittest.mock import patch

import pytest
from opendbc.can import CANPacker
from openpilot.cereal import messaging
from openpilot.system.hardware import prius_park


class TestPriusPark:
  def setup_method(self):
    self.monitor = prius_park.PriusPark()
    self.packer = CANPacker('toyota_nodsu_pt_generated')
    self.now = 100.
    self.start = 95.
    self.cs = messaging.new_message('carState', valid=True)
    self.cs.carState.canValid = True
    self.cs.carState.gearShifter = 'park'
    self.cs.carState.standstill = True
    self.cp = messaging.new_message('carParams', valid=True)
    self.cp.carParams.carFingerprint = 'TOYOTA_PRIUS'
    self.cp.logMonoTime = int(97e9)
    self.ps = messaging.new_message('pandaStates', 1, valid=True)
    self.ss = messaging.new_message('selfdriveState', valid=True)
    self.sm = messaging.SubMaster(['pandaStates', 'carState', 'carParams', 'selfdriveState'], poll='pandaStates')

  def tick(self, gear=32, speed=0, ignition=True, fresh=True, can=True, bus=0):
    self.now += 0.125
    ts = int(self.now * 1e9)
    self.ps.logMonoTime = ts
    msgs = [self.ps]
    if fresh and self.start is not None:
      self.cs.logMonoTime = self.ss.logMonoTime = ts
      msgs.extend([self.cs, self.ss, self.cp])
    self.sm.update_msgs(self.now, msgs)
    frames = [self.packer.make_can_msg('WHEEL_SPEEDS', bus, {f'WHEEL_SPEED_{wh}': speed for wh in ('FL', 'FR', 'RL', 'RR')})]
    if gear is not None:
      frames.append(self.packer.make_can_msg('GEAR_PACKET', bus, {'GEAR': gear}))
    packet = messaging.new_message('can', len(frames), valid=True)
    packet.logMonoTime = ts
    for f, (addr, data, src) in zip(packet.can, frames, strict=True):
      f.address, f.dat, f.src = addr, data, src
    with patch.object(prius_park, 'time', SimpleNamespace(monotonic=lambda: self.now)), \
         patch.object(messaging, 'sub_sock', lambda _: object()), patch.object(messaging, 'drain_sock', lambda _: [packet] if can else []):
      return self.monitor.update(self.sm, ignition, self.start)

  def enter(self):
    for _ in range(20):
      assert not self.tick()
    assert self.tick()
    self.start = None  # card is stopped; no more carState
    for i in range(32):
      assert self.tick(gear=32 if i % 8 == 7 else None)

  @pytest.mark.parametrize('gear', [0, 1, 8, 16, 63])
  def test_wake_without_card(self, gear):
    self.enter()
    # Debounced exit: 2 bad polls still hold, 3rd wakes.
    assert self.tick(gear=gear)
    assert self.tick(gear=gear)
    assert not self.tick(gear=gear)
    assert not self.tick()

  def test_no_park_at_stoplight(self):
    self.cs.carState.gearShifter = 'drive'
    assert not any(self.tick() for _ in range(25))

  @pytest.mark.parametrize('case', ['engaged', 'allowed', 'invalid', 'moving', 'wrong_car', 'old_cp', 'stale', 'bad_wheel', 'wrong_bus', 'gear_disagrees'])
  def test_guard(self, case):
    if case == 'engaged':
      self.ss.selfdriveState.enabled = True
    if case == 'allowed':
      self.ps.pandaStates[0].controlsAllowed = True
    if case == 'invalid':
      self.cs.valid = False
    if case == 'moving':
      self.cs.carState.standstill = False
    if case == 'wrong_car':
      self.cp.carParams.carFingerprint = 'TOYOTA_COROLLA'
    if case == 'old_cp':
      self.cp.logMonoTime = int(80e9)
    if case == 'bad_wheel':
      self.cs.carState.vehicleSensorsInvalid = True
    assert not self.tick()
    assert not any(self.tick(fresh=case != 'stale', bus=2 if case == 'wrong_bus' else 0,
                             gear=0 if case == 'gear_disagrees' else 32) for _ in range(25))

  def test_poll_gap_does_not_count_as_park_time(self):
    assert not self.tick()
    self.now += 3.
    assert not self.tick()
    assert not self.monitor.inhibit

  def test_stalled_monitor_wakes(self):
    self.enter()
    self.now += 1.5
    assert not self.tick()
    assert self.monitor.inhibit

  def test_motion_wakes(self):
    self.enter()
    assert self.tick(speed=2)
    assert self.tick(speed=2)
    assert not self.tick(speed=2)

  @pytest.mark.parametrize('can', [False, True])
  def test_stale_can_releases_and_inhibits_reentry(self, can):
    self.enter()
    for _ in range(30):
      if not self.tick(gear=None, can=can):
        break
    assert not self.monitor.holding and self.monitor.inhibit
    self.start = 95.
    assert not any(self.tick() for _ in range(30))
    assert not self.tick(ignition=False)
    assert not self.monitor.inhibit

  def test_ignition_off(self):
    self.enter()
    assert not self.tick(ignition=False)
    assert self.monitor.sock is None
