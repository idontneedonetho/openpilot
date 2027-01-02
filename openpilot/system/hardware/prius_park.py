"""Prius Park -> offroad. Only pandad, not card, continues publishing CAN offroad."""
import time

from opendbc.can import CANParser
from opendbc.car import Bus
from opendbc.car.toyota.values import CAR, DBC
from openpilot.cereal import messaging
from openpilot.common.swaglog import cloudlog


class PriusPark:
  def __init__(self):
    self.sock = None
    self.parser: CANParser | None = None
    self.since = 0.
    self.last_poll = 0.
    self.holding = False
    self.inhibit = False
    self.bad_polls = 0

  def _reset(self) -> bool:
    self.sock = None
    self.parser = None
    self.holding = False
    return False

  def update(self, sm, ignition: bool, started_ts: float | None) -> bool:
    if not ignition:
      self.inhibit = False
      return self._reset()
    if self.inhibit:
      return False

    try:
      return self._update(sm, started_ts, time.monotonic())
    except Exception:
      # A broken optional monitor must never prevent normal ignition startup.
      cloudlog.exception("Disabling Prius Park monitor until ignition off")
      self.inhibit = True
      return self._reset()

  def _update(self, sm, started_ts: float | None, now: float) -> bool:
    if self.sock is not None and now - self.last_poll > 1.0:
      self.inhibit = self.holding
      return self._reset()
    self.last_poll = now
    if not self.holding:
      # Require identification this onroad cycle, fresh disengaged controls and a real Park shift, not just zero speed.
      if (started_ts is None or sm.logMonoTime['carParams'] / 1e9 < started_ts or not sm.valid['carParams'] or
          sm['carParams'].carFingerprint != CAR.TOYOTA_PRIUS):
        return self._reset()
      cs = sm['carState']
      if (not sm.all_valid(['carState', 'selfdriveState', 'pandaStates']) or not sm['pandaStates'] or
          any(not 0 <= now - sm.logMonoTime[s] / 1e9 < 0.25 for s in ('carState', 'selfdriveState', 'pandaStates')) or
          sm['selfdriveState'].enabled or any(p.controlsAllowed for p in sm['pandaStates']) or cs.cruiseState.enabled or
          not cs.canValid or cs.vehicleSensorsInvalid or not cs.standstill or cs.gearShifter != 'park'):
        return self._reset()
      if self.sock is None:
        self.parser = CANParser(DBC[CAR.TOYOTA_PRIUS][Bus.pt], [('GEAR_PACKET', 0), ('WHEEL_SPEEDS', 0)], 0)
        self.sock = messaging.sub_sock('can')
        self.since = now
        return False

    # Keep the same passive reader across the transition. No cached carState can hold us offroad.
    assert self.parser is not None and self.sock is not None
    for msg in messaging.drain_sock(self.sock):
      if not msg.valid:
        self.inhibit = self.holding
        return self._reset()
      frames = [(f.address, bytes(f.dat), 0) for f in msg.can if f.src == 0 and f.address in self.parser.addresses]
      if not frames:
        continue
      if any(len(data) != 8 for _, data, _ in frames):
        self.inhibit = self.holding
        return self._reset()
      updated = self.parser.update([(msg.logMonoTime, frames)])
      # Toyota TSS-P GEAR_PACKET: 32 = P. Wheel speeds must all be zero.
      # Check only the four speed signals; FAULT bits can be set while parked.
      if ((0x3BC in updated and self.parser.vl['GEAR_PACKET']['GEAR'] != 32) or
          (0xAA in updated and any(self.parser.vl['WHEEL_SPEEDS'][f'WHEEL_SPEED_{wh}'] for wh in ('FL', 'FR', 'RL', 'RR')))):
        if self.holding:
          # Debounce exit: a single stray frame (e.g. one GEAR/WHEEL blip) should
          # not flip the car back onroad while parked. Require 3 bad polls.
          self.bad_polls += 1
          if self.bad_polls < 3:
            return True
          self.bad_polls = 0
        return self._reset()
      if self.holding:
        self.bad_polls = 0

    # Allow two gear broadcasts after opening the socket; never enter on cached carState alone.
    if not self.holding and now - self.since < 2.5:
      return False
    # Gear broadcasts about once a second (~1.03s) plus on shifts; wheel speeds arrive at ~83 Hz.
    now = time.monotonic()
    gear_age = now - self.parser.ts_nanos['GEAR_PACKET'].get('GEAR', 0) / 1e9
    wheel_age = now - self.parser.ts_nanos['WHEEL_SPEEDS'].get('WHEEL_SPEED_FL', 0) / 1e9
    if not (0 <= gear_age < 3.5 and 0 <= wheel_age < 1.0):
      self.inhibit = True  # don't cycle on/off if offroad CAN drops out
      return self._reset()
    self.holding = True
    return True
