"""Read-only Prius LTA timing audit. Use --live while parked or pass local rlog.zst files.

Counters are paired in capture order within a source. Bus 128 is a Panda TX echo,
not evidence of gateway delivery. EPS states are observations, not acknowledgments.
No device configuration, CAN transmission or persistent logging.
"""
import argparse
import time
from collections import Counter
from pathlib import Path

import capnp
import zstandard as zstd
from opendbc.car.toyota.toyotacan import toyota_checksum
from openpilot.cereal import log, messaging


class Audit:
  def __init__(self):
    self.last = {}
    self.counts = Counter()
    self.intervals = Counter()
    self.elapsed = Counter()

  def feed(self, event):
    if event.which() != 'can':
      return
    if not event.valid:
      self.counts['invalid_batches'] += 1
      self.last.clear()
      return
    t = event.logMonoTime
    for frame in event.can:
      bus, addr = frame.src, frame.address
      if bus not in (0, 2, 128) or addr not in (401, 740, 610) or (addr == 610 and bus != 0):
        continue
      d = frame.dat
      key = bus, addr
      if len(d) != (5 if addr == 740 else 8) or toyota_checksum(addr, None, d) != d[-1]:
        self.last.pop(key, None)
        self.counts['invalid_frames'] += 1
        continue
      if addr == 610:
        self.counts[f'EPS_state_{d[1] >> 3}'] += 1
        continue
      counter = (d[0] >> 1) & 63
      if key in self.last:
        dt = t - self.last[key][0]
        if 0 < dt <= 60_000_000:
          self.intervals[key] += 1
          self.elapsed[key] += dt
        else:
          self.counts[f'bus{bus}_0x{addr:x}_irregular_interval'] += 1
      self.last[key] = t, counter
      if addr != 401:
        continue
      if bool(d[0] & 1) != bool(d[3] & 2):
        self.counts['request_bit_mismatch'] += 1
        continue
      if d[0] & 1:
        self.counts[f'bus{bus}_requests'] += 1
        prev = self.last.get((bus, 740))
        if prev and 0 <= t - prev[0] <= 40_000_000:
          self.counts[f'bus{bus}_paired'] += 1
          self.counts[f'bus{bus}_offset_one'] += int((counter - prev[1]) % 64 == 1)

  def summary(self):
    result = dict(self.counts)
    for (bus, addr), n in self.intervals.items():
      result[f'bus{bus}_0x{addr:x}_mean_ms'] = round(self.elapsed[bus, addr] / n / 1e6, 3)
    return result


def live(audit):
  sock = messaging.sub_sock('can', timeout=200)
  deadline = time.monotonic() + 10
  while time.monotonic() < deadline:
    event = messaging.recv_one(sock)
    if event is not None:
      audit.feed(event)


def saved(path, audit):
  if not path.is_file():
    raise ValueError('Expected a local rlog.zst file')
  with path.open('rb') as f, zstd.ZstdDecompressor().stream_reader(f) as stream:
    raw = stream.read(128 * 1024 * 1024 + 1)
  if len(raw) > 128 * 1024 * 1024:
    raise ValueError('Segment exceeds 128 MiB uncompressed')
  try:
    for event in log.Event.read_multiple_bytes(raw):
      audit.feed(event)
  except capnp.KjException:
    audit.counts['partial_or_corrupt_log'] += 1


if __name__ == '__main__':
  cli = argparse.ArgumentParser(description=__doc__)
  cli.add_argument('--live', action='store_true', help='Subscribe for 10 seconds while parked')
  cli.add_argument('files', nargs='*', type=Path)
  args = cli.parse_args()
  if args.live == bool(args.files):
    cli.error('Use either --live or one or more local rlog.zst files')
  print('128 = TX echo only. EPS state 1 = standby, 5 = active. No delivery inference.')
  for index, source in enumerate(args.files or [None], 1):
    audit = Audit()
    if source is None:
      live(audit)
    else:
      saved(source, audit)
    print(index, audit.summary() or 'No relevant samples')
