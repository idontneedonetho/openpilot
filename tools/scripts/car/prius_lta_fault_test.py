"""In-process CarInterface fault injection; no vehicle access or output packets saved.
Pass a local angle-mode Prius rlog.zst covering 1.2 seconds after initial engagement.
Runs the installed CarInterface with and without an in-memory experimental guard.
Only the test input is changed. No sockets, no commands sent, no edits to the vehicle controller.
A pass means the guard inhibited simulated requests, NOT that the EPS accepts steering.
"""
import argparse
import sys
from pathlib import Path

from opendbc.car import Bus
from opendbc.car.toyota.interface import CarInterface
from opendbc.car.toyota.toyotacan import toyota_checksum
from openpilot.tools.lib.logreader import LogReader


class PriusLtaGuard:
  # Bench hypotheses, NOT calibrated engagement limits. 25 Hz status, 100 Hz control.
  ACK_NS = 120_000_000
  STALE_NS = 100_000_000

  def __init__(self):
    self.failed = False
    self.started: int | None = None
    self.last_status: int | None = None
    self.confirmed = False
    self.ready = False

  def _timed_out(self, now: int) -> bool:
    if self.last_status is None or not 0 <= now - self.last_status < self.STALE_NS:
      return True
    return self.started is not None and (now < self.started or (not self.confirmed and now - self.started >= self.ACK_NS))

  def observe(self, now: int, status: int, states: list[float], valid: bool):
    # Only the checked EPS_STATUS stream counts. Never accept a cached active state.
    fresh = valid and status > 0 and 0 <= now - status < self.STALE_NS
    if self.started is not None:
      if not fresh or self.last_status is None or status < self.last_status or self._timed_out(now):
        self.failed = True
      elif status > self.last_status and status > self.started:
        for state in states:
          if state == 5:
            self.confirmed = True
          elif self.confirmed or state != 1:
            self.failed = True
    self.last_status = status
    if states:
      self.ready = states[-1] == 1
    self.ready = self.ready and fresh

  def allow(self, requested: bool, now: int) -> bool:
    if not requested:
      self.started = None
      self.confirmed = False
      return False
    if self.started is None:
      if not self.ready:
        self.failed = True
      self.started = now
    if self._timed_out(now):
      self.failed = True
    return not self.failed


def trial(cp, stream, mode, guarded):
  guard = PriusLtaGuard()
  ci = CarInterface(cp)
  cc = start = trip = None
  active = after = inhibited = 0
  dt = -1.
  for m in stream:
    t = m.logMonoTime
    if m.which() == 'carControl':
      cc = m.carControl
    if m.which() != 'can':
      continue
    dt = (t - start)/1e6 if start is not None else -1
    if dt > 1200:
      break
    packets = []
    for a in m.can:
      d = bytes(a.dat)
      if a.src == 0 and a.address == 610 and dt > 0:
        if mode == 'silence' and dt >= 500:
          continue
        if mode == 'active' or (mode in ('dropout', 'silence') and dt < 500):
          s = bytearray(d)
          s[1] = (s[1] & 7) | (5 << 3)
          s[-1] = toyota_checksum(610, None, s)
          d = bytes(s)
      packets.append((a.address, d, a.src))
    cs = ci.update([(t, packets)])
    if cc is None or (start is None and not cs.canValid):
      continue
    if cc.latActive and start is None:
      start = t
    command = cc
    if guarded:
      parser = ci.can_parsers[Bus.pt]
      guard.observe(t, parser.ts_nanos['EPS_STATUS']['LTA_STATE'], parser.vl_all['EPS_STATUS']['LTA_STATE'], cs.canValid)
      copy = cc.as_builder()
      copy.latActive = guard.allow(cc.latActive, t)
      command = copy.as_reader()
    if start is not None and guard.failed and trip is None:
      trip = round((t - start)/1e6, 2)
    # Continue the recorded control even after the simulated fault to check suppression.
    _, frames = ci.apply(command, t)
    for addr, d, bus in frames:
      if start is not None and addr == 401 and bus == 0:
        requested = bool(d[0] & 1 or d[3] & 2 or d[5])
        active += int(requested)
        if trip is not None:
          after += int(requested)
          inhibited += int(not requested)
  if not active or dt < 1190:
    raise ValueError('Insufficient engagement')
  print('test guard' if guarded else 'baseline', mode, 'fault_ms', trip, 'requests', active, 'after_fault', after, 'inhibited', inhibited)
  if guarded:
    if mode == 'active':
      assert trip is None and active >= 50
    else:
      assert trip is not None and not after and inhibited > 0
      low, high = {'standby': (120, 170), 'dropout': (500, 575), 'silence': (550, 650)}[mode]
      assert low <= trip <= high


if __name__ == '__main__':
  if not __debug__:
    sys.exit('Run with assertions enabled')
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('file', type=Path)
  args = parser.parse_args()
  if not args.file.is_file():
    raise ValueError('Local trial log required')
  logs = [m for m in LogReader(str(args.file.resolve()), sort_by_time=True) if m.which() in ('can', 'carControl', 'carParams')]
  params = next(m.carParams for m in logs if m.which() == 'carParams')
  assert params.carFingerprint == 'TOYOTA_PRIUS' and params.steerControlType == 'angle'
  assert any(f.ecu == 'eps' and f.fwVersion.rstrip(bytes(1)) == b'8965B47070' for f in params.carFw)
  for condition in ('standby', 'active', 'dropout', 'silence'):
    trial(params, logs, condition, False)
    trial(params, logs, condition, True)
  print('PASS: simulated watchdog only; not a physical steering test')
