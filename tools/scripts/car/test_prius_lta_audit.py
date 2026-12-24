from unittest.mock import patch

import zstandard as zstd
from opendbc.car.toyota.toyotacan import toyota_checksum
from openpilot.cereal import messaging
from tools.scripts.car.prius_lta_audit import Audit, live, saved


def example(t, addr, bus, first, bad=False):
  msg = messaging.new_message('can', 1, valid=True)
  msg.logMonoTime = t
  data = bytearray(5 if addr == 740 else 8)
  data[0] = first
  data[3] = 2 if addr == 401 else 0
  data[-1] = toyota_checksum(addr, None, data) ^ int(bad)
  msg.can[0].address, msg.can[0].src, msg.can[0].dat = addr, bus, bytes(data)
  return msg


def test_pairs():
  audit = Audit()
  audit.feed(example(1, 740, 2, 126))
  audit.feed(example(2, 401, 128, 1))
  audit.feed(example(3, 401, 2, 1))
  audit.feed(example(40_000_002, 401, 2, 1))
  audit.feed(example(40_000_003, 401, 2, 1, bad=True))
  assert audit.summary() == {'bus128_requests': 1, 'bus2_requests': 2, 'bus2_paired': 1, 'bus2_offset_one': 1,
                             'bus2_0x191_mean_ms': 40.0, 'invalid_frames': 1}


def test_partial(tmp_path):
  raw = example(1, 401, 2, 1).to_bytes()
  path = tmp_path / 'rlog.zst'
  path.write_bytes(zstd.ZstdCompressor().compress(raw + raw[:-8]))
  audit = Audit()
  saved(path, audit)
  assert audit.summary() == {'bus2_requests': 1, 'partial_or_corrupt_log': 1}


def test_live():
  audit = Audit()
  batch = example(1, 401, 2, 1)
  with patch('tools.scripts.car.prius_lta_audit.time') as clock, patch.object(messaging, 'sub_sock') as sub, \
       patch.object(messaging, 'recv_one', side_effect=[None, batch]):
    clock.monotonic.side_effect = [0, 1, 2, 11]
    live(audit)
    sub.assert_called_once_with('can', timeout=200)
  assert audit.summary() == {'bus2_requests': 1}
