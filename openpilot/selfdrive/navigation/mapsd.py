#!/usr/bin/env python3
import time

import numpy as np

import openpilot.cereal.messaging as messaging
from msgq.visionipc import VisionIpcServer
from openpilot.cereal.visionipc import VisionStreamType
from openpilot.common.params import Params
from openpilot.common.realtime import Ratekeeper
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.navigation.helpers import latest_gps_source
from openpilot.selfdrive.navigation.pmtiles import PMTiles
from openpilot.selfdrive.navigation.renderer import SIZE, MapRenderer
from openpilot.selfdrive.navigation.route import RouteTracker
from openpilot.selfdrive.navigation.tiles import LocalTiles, RemoteTiles, default_local_tiles_path

RETRY_SECONDS = 10


def _route_inside_bounds(route: np.ndarray, archive: PMTiles) -> bool:
  min_lon, min_lat = route.min(axis=0)
  max_lon, max_lat = route.max(axis=0)
  return archive.covers(float(min_lon), float(min_lat)) and archive.covers(float(max_lon), float(max_lat))


class MapsD:
  def __init__(self, params=None, local_path=None):
    self.params = params if params is not None else Params()
    self.local_path = local_path
    self.local_renderer = None
    self.remote_renderer = None
    self.remote_url = None
    self.tracker = None
    self.route = np.empty((0, 2))
    self.prefetched = set()
    self.retry_at = 0.0
    self.remote_retry_at = 0.0

  @property
  def renderer(self):
    return self.remote_renderer or self.local_renderer

  @renderer.setter
  def renderer(self, value):
    if value is None:
      self.close()
    else:
      self.local_renderer = value

  def _ensure_local(self):
    path = self.local_path if self.local_path is not None else default_local_tiles_path()
    if self.local_renderer is None and path.is_file():
      self.local_renderer = MapRenderer(PMTiles(LocalTiles(path)))
    return self.local_renderer

  def _ensure_remote(self):
    url = (self.params.get('NavTilesUrl') or '').strip() or None
    if self.remote_renderer is not None and url != self.remote_url:
      self.remote_renderer.archive.close()
      self.remote_renderer = None
      self.prefetched.discard('remote')
    if self.remote_renderer is None:
      self.remote_renderer = MapRenderer(PMTiles(RemoteTiles(url=url)))
      self.remote_url = url
    return self.remote_renderer

  def update(self, sm) -> tuple[np.ndarray, int]:
    """The map frame for the latest messages: black with a zero timestamp without a usable map, never stale."""
    if sm.updated['navRoute']:
      route = np.array([(c.longitude, c.latitude) for c in sm['navRoute'].coordinates], dtype=np.float64).reshape((-1, 2))
      if not np.array_equal(route, self.route):
        self.route = route
        self.tracker = RouteTracker(route) if len(route) >= 2 else None  # progress along the route starts over
        self.prefetched.clear()
    now = time.monotonic()
    source = latest_gps_source(sm)
    try:
      if self.tracker is not None and now >= self.retry_at:
        local = self._ensure_local()
        use_local = local is not None and _route_inside_bounds(self.route, local.archive)
        if use_local:
          renderer, kind = local, 'local'
        elif now >= self.remote_retry_at:
          try:
            renderer, kind = self._ensure_remote(), 'remote'
          except Exception:
            if local is not None and source is not None and local.archive.covers(sm[source].longitude, sm[source].latitude):
              cloudlog.exception('mapsd.remote_fallback_to_local')
              renderer, kind = local, 'local'
              self.remote_retry_at = now + RETRY_SECONDS
            else:
              raise
        elif local is not None and source is not None and local.archive.covers(sm[source].longitude, sm[source].latitude):
          renderer, kind = local, 'local'
        else:
          return np.zeros((SIZE, SIZE), dtype=np.uint8), 0
        if kind not in self.prefetched:
          # TODO: fetch the tiles more intelligently on demand
          # Every tile the route can show is fetched up front, so each render below is a cache hit.
          renderer.prefetch(self.route)
          self.prefetched.add(kind)
        if source is not None:
          gps = sm[source]
          # As in training, the map is centered on the route and headed along it, not at the GPS fix.
          image, valid = renderer.render(*self.tracker.snap(gps.longitude, gps.latitude), self.route)
          if valid:
            return image, sm.logMonoTime[source]
    except Exception:  # a failed fetch, or a corrupt cached tile
      cloudlog.exception('mapsd.render_failed')
      self.close()  # a changed archive needs a fresh reader
      self.retry_at = now + RETRY_SECONDS
    return np.zeros((SIZE, SIZE), dtype=np.uint8), 0

  def close(self):
    if self.local_renderer is not None:
      self.local_renderer.archive.close()
      self.local_renderer = None
    if self.remote_renderer is not None:
      self.remote_renderer.archive.close()
      self.remote_renderer = None
    self.remote_url = None
    self.prefetched.clear()


def main():
  rk = Ratekeeper(20.0)
  sm = messaging.SubMaster(['gpsLocation', 'gpsLocationExternal', 'navRoute'])
  server = VisionIpcServer('mapsd')
  server.create_buffers_with_sizes(VisionStreamType.VISION_STREAM_MAP, 4, SIZE, SIZE, SIZE * SIZE, SIZE, SIZE * SIZE)
  server.start_listener()
  mapsd = MapsD()
  try:
    while True:
      sm.update(0)
      image, timestamp = mapsd.update(sm)
      server.send(VisionStreamType.VISION_STREAM_MAP, image.tobytes(), rk.frame, timestamp, time.monotonic_ns())
      rk.keep_time()
  finally:
    mapsd.close()


if __name__ == '__main__':
  main()
