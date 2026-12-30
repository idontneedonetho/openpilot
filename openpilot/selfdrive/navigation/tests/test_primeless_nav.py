import struct
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import requests

from openpilot.selfdrive.navigation.mapsd import MapsD
from openpilot.selfdrive.navigation.navd import RouteEngine
from openpilot.selfdrive.navigation.pmtiles import PMTiles
from openpilot.selfdrive.navigation.tests.test_navigation import RangeHandler, RangeServer, make_archive, mapbox_response
from openpilot.selfdrive.navigation.tiles import LocalTiles, RemoteTiles


def bounded_archive(bounds: tuple[float, float, float, float], max_zoom: int = 15) -> bytes:
  data = bytearray(make_archive(max_zoom=max_zoom))
  struct.pack_into('<4i', data, 102, *(round(v * 1e7) for v in bounds))
  return bytes(data)


def make_sm(route: list[tuple[float, float]], gps: tuple[float, float] = (-81.38, 28.54), has_fix: bool = True):
  coords = [SimpleNamespace(longitude=lon, latitude=lat) for lon, lat in route]
  sm = MagicMock()
  sm.updated = {'navRoute': True}
  sm.valid = {'gpsLocation': has_fix, 'gpsLocationExternal': False}
  sm.recv_time = {'gpsLocation': time.monotonic()}
  sm.logMonoTime = {'gpsLocation': 123456}
  sm.__getitem__.side_effect = lambda key: (
    SimpleNamespace(coordinates=coords)
    if key == 'navRoute'
    else SimpleNamespace(hasFix=has_fix, longitude=gps[0], latitude=gps[1], bearingDeg=0.0)
  )
  return sm


class TestPrimelessNav(unittest.TestCase):
  def test_navd_uses_mapbox_token_param_without_comma_api(self):
    params = MagicMock()
    values = {'MapboxToken': '  pk.test-token\n'}
    params.get.side_effect = values.get
    sm = MagicMock()
    pm = MagicMock()
    with patch('openpilot.selfdrive.navigation.navd.Api') as api, \
         patch('openpilot.selfdrive.navigation.navd.requests.get', return_value=mapbox_response([])) as get:
      engine = RouteEngine(sm, pm, params=params)
      engine.last_position = (-81.38, 28.54)
      engine.calculate_route((-81.30, 28.60))
      api.assert_not_called()
      self.assertTrue(get.call_args.args[0].startswith('https://api.mapbox.com/directions/v5/mapbox/driving-traffic/'))
      self.assertEqual(get.call_args.kwargs['params']['access_token'], 'pk.test-token')

  def test_navd_falls_back_to_env_token_and_scrubs_logs(self):
    params = MagicMock()
    params.get.side_effect = lambda k: None
    with patch.dict('os.environ', {'MAPBOX_TOKEN': 'pk.env-secret'}), \
         patch('openpilot.selfdrive.navigation.navd.Api') as api, \
         patch('openpilot.selfdrive.navigation.navd.cloudlog') as cloudlog, \
         patch('openpilot.selfdrive.navigation.navd.requests.get',
               side_effect=requests.exceptions.ConnectionError('https://api.mapbox.com/?access_token=pk.env-secret')):
      engine = RouteEngine(MagicMock(), MagicMock(), params=params)
      engine.last_position = (-81.38, 28.54)
      engine.calculate_route((-81.30, 28.60))
      api.assert_not_called()
      logged = ' '.join(str(c) for c in cloudlog.warning.call_args_list + cloudlog.event.call_args_list)
      self.assertNotIn('pk.env-secret', logged)
      self.assertNotIn('-81.38', logged)
      self.assertNotIn('28.54', logged)
      cloudlog.exception.assert_not_called()

  def test_navd_http_error_does_not_log_body(self):
    params = MagicMock()
    params.get.side_effect = {'MapboxToken': 'pk.test'}.get
    bad = MagicMock(status_code=403, text='secret-response-body')
    bad.raise_for_status.side_effect = requests.exceptions.HTTPError('403')
    with patch('openpilot.selfdrive.navigation.navd.cloudlog') as cloudlog, \
         patch('openpilot.selfdrive.navigation.navd.requests.get', return_value=bad):
      engine = RouteEngine(MagicMock(), MagicMock(), params=params)
      engine.last_position = (-81.38, 28.54)
      engine.calculate_route((-81.30, 28.60))
      logged = ' '.join(str(c) for c in cloudlog.event.call_args_list + cloudlog.warning.call_args_list)
      self.assertNotIn('secret-response-body', logged)

  def test_pmtiles_bounds_and_covers(self):
    data = bounded_archive((-87.7, 24.4, -79.9, 31.1))
    source = MagicMock(size=len(data))
    source.read.side_effect = lambda off, length: data[off:off + length]
    archive = PMTiles(source)
    self.assertEqual(archive.bounds, (-87.7, 24.4, -79.9, 31.1))
    self.assertTrue(archive.covers(-81.38, 28.54))
    self.assertFalse(archive.covers(-84.39, 33.75))

  def test_local_tiles_reads_exact_bytes(self):
    with tempfile.TemporaryDirectory() as tmp:
      path = Path(tmp) / 'map.pmtiles'
      payload = bounded_archive((-87.7, 24.4, -79.9, 31.1))
      path.write_bytes(payload)
      tiles = LocalTiles(path)
      try:
        self.assertEqual(tiles.size, len(payload))
        self.assertEqual(tiles.read(0, 127), payload[:127])
        tiles.prefetch([(0, 127)])
      finally:
        tiles.close()

  def test_remote_tiles_direct_url_skips_comma_api(self):
    with tempfile.TemporaryDirectory() as tmp:
      server = RangeServer(('127.0.0.1', 0), RangeHandler)
      server.archive = bounded_archive((-180.0, -85.0, 180.0, 85.0))
      server.etag = '"v1"'
      server.ignore_range = False
      server.requests = []
      threading.Thread(target=server.serve_forever, kwargs={'poll_interval': 0.01}, daemon=True).start()
      try:
        url = f'http://127.0.0.1:{server.server_port}/world.pmtiles'
        with patch('openpilot.selfdrive.navigation.tiles.Paths.comma_home', return_value=tmp), \
             patch('openpilot.selfdrive.navigation.tiles.PC', True), \
             patch('openpilot.selfdrive.navigation.tiles.Api') as api:
          tiles = RemoteTiles(url=url)
          try:
            api.assert_not_called()
            self.assertEqual(tiles.size, len(server.archive))
          finally:
            tiles.close()
      finally:
        server.shutdown()
        server.server_close()

  def test_remote_tiles_protomaps_alias_resolves_latest_build(self):
    with tempfile.TemporaryDirectory() as tmp:
      server = RangeServer(('127.0.0.1', 0), RangeHandler)
      server.archive = bounded_archive((-180.0, -85.0, 180.0, 85.0))
      server.etag = '"daily"'
      server.ignore_range = False
      server.requests = []
      threading.Thread(target=server.serve_forever, kwargs={'poll_interval': 0.01}, daemon=True).start()
      try:
        builds_resp = MagicMock()
        builds_resp.json.return_value = [{'key': '20261228.pmtiles'}]
        builds_resp.raise_for_status.return_value = None
        orig_get = requests.Session.get

        def fake_get(self_s, url, **kwargs):
          if url.endswith('builds.json'):
            return builds_resp
          self.assertEqual(url, 'https://build.protomaps.com/20261228.pmtiles')
          return orig_get(self_s, f'http://127.0.0.1:{server.server_port}/20261228.pmtiles', **kwargs)

        with patch('openpilot.selfdrive.navigation.tiles.Paths.comma_home', return_value=tmp), \
             patch('openpilot.selfdrive.navigation.tiles.PC', True), \
             patch('openpilot.selfdrive.navigation.tiles.Api') as api, \
             patch.object(requests.Session, 'get', fake_get):
          tiles = RemoteTiles(url='protomaps')
          try:
            api.assert_not_called()
            self.assertEqual(tiles.size, len(server.archive))
          finally:
            tiles.close()
      finally:
        server.shutdown()
        server.server_close()

  def test_mapsd_uses_local_inside_bounds_and_streams_outside(self):
    with tempfile.TemporaryDirectory() as tmp:
      fl_path = Path(tmp) / 'map.pmtiles'
      fl_path.write_bytes(bounded_archive((-87.7, 24.4, -79.9, 31.1), max_zoom=0))
      world_archive = bounded_archive((-180.0, -85.0, 180.0, 85.0), max_zoom=0)

      params = MagicMock()
      params.get.side_effect = {'NavTilesUrl': 'https://example.invalid/world.pmtiles'}.get
      mapsd = MapsD(params=params, local_path=fl_path)
      try:
        with patch('openpilot.selfdrive.navigation.mapsd.RemoteTiles') as remote_cls:
          mapsd.update(make_sm([(-81.38, 28.54), (-81.30, 28.60)], gps=(-81.38, 28.54)))
          remote_cls.assert_not_called()
          self.assertIsNotNone(mapsd.local_renderer)
          self.assertIn('local', mapsd.prefetched)

        fake_remote = MagicMock(size=len(world_archive))
        fake_remote.read.side_effect = lambda off, length: world_archive[off:off + length]
        with patch('openpilot.selfdrive.navigation.mapsd.RemoteTiles', return_value=fake_remote) as remote_cls:
          mapsd.update(make_sm([(-81.38, 28.54), (-84.39, 33.75)], gps=(-84.39, 33.75)))
          remote_cls.assert_called_once_with(url='https://example.invalid/world.pmtiles')
          self.assertIn('remote', mapsd.prefetched)
      finally:
        mapsd.close()

  def test_mapsd_falls_back_to_local_when_remote_fails_and_keeps_rendering(self):
    with tempfile.TemporaryDirectory() as tmp:
      fl_path = Path(tmp) / 'map.pmtiles'
      fl_path.write_bytes(bounded_archive((-87.7, 24.4, -79.9, 31.1), max_zoom=0))
      params = MagicMock()
      params.get.side_effect = {'NavTilesUrl': 'https://example.invalid/world.pmtiles'}.get
      mapsd = MapsD(params=params, local_path=fl_path)
      try:
        sm = make_sm([(-81.38, 28.54), (-84.39, 33.75)], gps=(-81.38, 28.54))
        with patch('openpilot.selfdrive.navigation.mapsd.RemoteTiles', side_effect=OSError('offline')):
          img1, ts1 = mapsd.update(sm)
          self.assertEqual(img1.shape, (256, 256))
          self.assertGreater(mapsd.remote_retry_at, 0.0)
          self.assertEqual(mapsd.retry_at, 0.0)
          self.assertIn('local', mapsd.prefetched)
          # Second tick during remote backoff should still use local without retrying remote
          img2, ts2 = mapsd.update(sm)
          self.assertEqual(img2.shape, (256, 256))
          self.assertIsNotNone(mapsd.local_renderer)
          self.assertEqual(ts1, ts2)
      finally:
        mapsd.close()


if __name__ == '__main__':
  unittest.main()
