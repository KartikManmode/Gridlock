import { useEffect, useRef, useState, useMemo } from 'react';
import maplibregl from 'maplibre-gl';
import { MapboxOverlay } from '@deck.gl/mapbox';
import { ColumnLayer, ScatterplotLayer } from '@deck.gl/layers';
import { TripsLayer } from '@deck.gl/geo-layers';
import { geohashToPolygonCoordinates, getCongestionColor } from '../utils/geohash';
import { checkWebGLSupport } from '../utils/webgl';
import { Tactical2DMap } from './Tactical2DMap';
import { Maximize2, Box } from 'lucide-react';

// Free, keyless OpenFreeMap Dark vector style (crisp Bangalore roads, flyovers & labels)
const MAP_STYLE_URL = 'https://tiles.openfreemap.org/styles/dark';

export const MapLibreHeatmap = ({
  zones,
  incidents,
  selectedZone,
  onSelectZone,
  slotIndex,
  forecastByZoneSlot = {},
}) => {
  // Check WebGL availability safely
  const [webglStatus] = useState(() => checkWebGLSupport());
  const [webglFailed, setWebglFailed] = useState(!webglStatus.supported);

  const mapContainerRef = useRef(null);
  const mapRef = useRef(null);
  const deckOverlayRef = useRef(null);
  const animFrameRef = useRef(null);
  const roadCacheRef = useRef(new Map());
  const realRoadsRef = useRef([]);
  const tripsDataRef = useRef([]);
  const markersRef = useRef([]);
  const [hoveredZone, setHoveredZone] = useState(null);
  const [tooltipPos, setTooltipPos] = useState(null);
  const [isMapReady, setIsMapReady] = useState(false);
  const [is3D, setIs3D] = useState(true);

  // Keep live references for map event listeners without stale closures
  const zonesRef = useRef(zones);
  zonesRef.current = zones;
  const incidentsRef = useRef(incidents);
  incidentsRef.current = incidents;
  const slotIndexRef = useRef(slotIndex);
  slotIndexRef.current = slotIndex;
  const forecastMapRef = useRef(forecastByZoneSlot);
  forecastMapRef.current = forecastByZoneSlot;

  // Lookup stored D+1 forecast for (zone, slot), or fall back cleanly to zone baseline
  const getSlotCongestion = (baseLevel, zoneId, slot) => {
    const stored = forecastMapRef.current?.[zoneId]?.[slot];
    if (stored && stored.predicted !== undefined && stored.predicted !== null) {
      const vol = Math.min(1.0, Math.max(0.02, Number(stored.predicted)));
      let level = 'LOW';
      if (vol >= 0.75) level = 'SEVERE';
      else if (vol >= 0.55) level = 'HIGH';
      else if (vol >= 0.35) level = 'MEDIUM';
      return {
        level,
        volume: parseFloat(vol.toFixed(3)),
        p10: stored.p10,
        p90: stored.p90,
        hasStored: true,
      };
    }
    const baseVol = baseLevel === 'SEVERE' ? 0.85 : baseLevel === 'HIGH' ? 0.65 : baseLevel === 'MEDIUM' ? 0.45 : 0.20;
    return { level: baseLevel || 'LOW', volume: baseVol, p10: null, p90: null, hasStored: false };
  };

  // Build GeoJSON features for zones
  const buildZonesGeoJSON = () => {
    const currentZones = zonesRef.current;
    const currentSlot = slotIndexRef.current;

    return {
      type: 'FeatureCollection',
      features: currentZones.map(zone => {
        const { level, volume } = getSlotCongestion(zone.current_congestion_level, zone.id, currentSlot);
        const colors = getCongestionColor(level);
        return {
          type: 'Feature',
          id: zone.id,
          properties: {
            id: zone.id,
            geohash: zone.geohash,
            junction_name: zone.junction_name,
            congestion_level: level,
            volume,
            capacity: zone.capacity,
            fill_color: colors.fillHex,
            border_color: colors.hex,
            zone_tier: zone.zone_tier || 'Core City',
          },
          geometry: {
            type: 'Polygon',
            coordinates: geohashToPolygonCoordinates(zone.geohash, zone.latitude, zone.longitude),
          },
        };
      }),
    };
  };

  // Build GeoJSON point features for clean radar nodes
  const buildZonePointsGeoJSON = () => {
    const currentZones = zonesRef.current;
    const currentSlot = slotIndexRef.current;

    return {
      type: 'FeatureCollection',
      features: currentZones
        .filter(zone => Number.isFinite(Number(zone.longitude)) && Number.isFinite(Number(zone.latitude)))
        .map(zone => {
          const lon = Number(zone.longitude);
          const lat = Number(zone.latitude);
          const { level, volume } = getSlotCongestion(zone.current_congestion_level, zone.id, currentSlot);
          const colors = getCongestionColor(level);
          return {
            type: 'Feature',
            id: zone.id,
            geometry: {
              type: 'Point',
              coordinates: [lon, lat],
            },
          properties: {
            id: zone.id,
            geohash: zone.geohash,
            junction_name: zone.junction_name,
            congestion_level: level,
            volume,
            weight: volume,
            color: colors.hex,
            capacity: zone.capacity,
            zone_tier: zone.zone_tier || 'Core City',
          },
        };
      }),
    };
  };

  // Build calibrated heatmap points (1 point per zone) so density matches actual congestion severity
  const buildHeatmapGeoJSON = () => {
    const currentZones = zonesRef.current;
    const currentSlot = slotIndexRef.current;
    const features = [];

    currentZones.forEach(zone => {
      const lon = Number(zone.longitude);
      const lat = Number(zone.latitude);
      if (!Number.isFinite(lon) || !Number.isFinite(lat)) return;
      const { volume } = getSlotCongestion(zone.current_congestion_level, zone.id, currentSlot);
      features.push({
        type: 'Feature',
        geometry: {
          type: 'Point',
          coordinates: [lon, lat],
        },
        properties: {
          weight: parseFloat(volume.toFixed(3)),
        },
      });
    });

    return { type: 'FeatureCollection', features };
  };

  // Helper: RGB color array for deck.gl layers
  const getCongestionRGB = (level) => {
    switch (level) {
      case 'SEVERE': return [239, 68, 68];
      case 'HIGH': return [249, 115, 22];
      case 'MEDIUM': return [234, 179, 8];
      default: return [34, 197, 94];
    }
  };

  // Extract real curved road geometries strictly inside Bangalore from loaded OpenFreeMap vector tiles
  const refreshRealRoadsFromTiles = () => {
    const map = mapRef.current;
    if (!map || !map.isStyleLoaded() || !map.getSource('openmaptiles')) return;

    try {
      const features = map.querySourceFeatures('openmaptiles', {
        sourceLayer: 'transportation',
        filter: ['match', ['get', 'class'], ['motorway', 'trunk', 'primary', 'secondary'], true, false],
      });

      const currentZones = zonesRef.current;
      const cache = roadCacheRef.current;

      // Keep arterial roads near monitored Bangalore junctions (avoids boxy rectangular grid cutoffs)
      const MAX_ZONE_DIST_SQ = 0.032 * 0.032; // ~3.5km around each junction

      for (const f of features) {
        const geom = f.geometry;
        if (!geom) continue;
        const lines = geom.type === 'LineString'
          ? [geom.coordinates]
          : geom.type === 'MultiLineString'
          ? geom.coordinates
          : [];

        for (const coords of lines) {
          if (!coords || coords.length < 2) continue;
          const mid = coords[Math.floor(coords.length / 2)];
          const [lon, lat] = mid;

          const key = `${lon.toFixed(4)},${lat.toFixed(4)},${coords.length}`;
          if (cache.has(key)) continue;

          // Find nearest junction in Bangalore
          let nearest = currentZones[0];
          let minDist = Infinity;
          for (const z of currentZones) {
            const zLon = Number(z.longitude);
            const zLat = Number(z.latitude);
            if (!Number.isFinite(zLon) || !Number.isFinite(zLat)) continue;
            const dLon = zLon - lon;
            const dLat = zLat - lat;
            const dist = dLon * dLon + dLat * dLat;
            if (dist < minDist) {
              minDist = dist;
              nearest = z;
            }
          }

          if (minDist > MAX_ZONE_DIST_SQ) continue;

          const roadClass = f.properties?.class || 'secondary';
          const priority = roadClass === 'motorway' ? 0 : roadClass === 'trunk' ? 1 : roadClass === 'primary' ? 2 : 3;

          cache.set(key, {
            coords,
            mid,
            roadClass,
            nearestZoneId: nearest?.id || 1,
            nearestBaseLevel: nearest?.current_congestion_level || 'LOW',
            dist: minDist,
            priority,
          });
        }
      }

      if (cache.size > 0) {
        const sorted = Array.from(cache.values()).sort((a, b) => a.priority - b.priority || a.dist - b.dist);
        realRoadsRef.current = sorted.slice(0, 1200);
        tripsDataRef.current = buildTrafficTrips();
      }
    } catch {
      // Ignore transient tile query errors during style reload
    }
  };

  // Build continuous, dense animated traffic streams across ALL of Bangalore
  const buildTrafficTrips = () => {
    const currentZones = zonesRef.current;
    const currentSlot = slotIndexRef.current;
    const roads = realRoadsRef.current;

    if (roads && roads.length > 0 && currentZones.length > 0) {
      const trips = [];
      const LOOP = 400;
      const DURATION = 180;

      roads.forEach((road, idx) => {
        const { volume } = getSlotCongestion(road.nearestBaseLevel, road.nearestZoneId, currentSlot);
        const baseOffset = (idx * 19) % LOOP;
        const len = Math.max(1, road.coords.length - 1);

        let color = [16, 185, 129]; // Emerald fast flow
        if (volume >= 0.72) color = [255, 55, 65];       // Electric Crimson
        else if (volume >= 0.52) color = [255, 145, 25]; // Neon Amber
        else if (volume >= 0.35) color = [56, 189, 248]; // Cyber Cyan

        // Exact seamless wrap-around [-LOOP, 0] so trails NEVER disappear at loop reset
        [-LOOP, 0].forEach((shift) => {
          const offset = baseOffset + shift;
          trips.push({
            path: road.coords,
            timestamps: road.coords.map((_, i) => offset + (i / len) * DURATION),
            color,
          });
        });
      });
      return trips;
    }

    return [];
  };

  // Build deck.gl layers (3D Hex Columns + Animated Trips)
  const buildDeckLayers = (currentTime) => {
    const currentZones = zonesRef.current;
    const currentSlot = slotIndexRef.current;

    const columnData = currentZones
      .filter(zone => Number.isFinite(Number(zone.longitude)) && Number.isFinite(Number(zone.latitude)))
      .map((zone) => {
        const { level, volume } = getSlotCongestion(zone.current_congestion_level, zone.id, currentSlot);
        return {
          ...zone,
          longitude: Number(zone.longitude),
          latitude: Number(zone.latitude),
          congestion_level: level,
          volume,
          color: getCongestionRGB(level),
        };
      });

    const columnLayer = new ColumnLayer({
      id: 'gridlock-3d-columns',
      data: columnData,
      diskResolution: 24,
      radius: 135,
      extruded: true,
      pickable: true,
      elevationScale: 1,
      getPosition: d => [d.longitude, d.latitude],
      getFillColor: d => [...d.color, 185],
      getLineColor: d => [...d.color, 240],
      lineWidthMinPixels: 1.5,
      getElevation: d => 18 + d.volume * 95,
      material: false,
      onHover: ({ object, x, y }) => {
        if (object) {
          setHoveredZone({
            ...object,
            forecast_volume: object.volume,
          });
          setTooltipPos({ x, y });
        } else {
          setHoveredZone(null);
          setTooltipPos(null);
        }
      },
      onClick: ({ object }) => {
        if (object) {
          onSelectZone(object);
        }
      },
      updateTriggers: {
        getFillColor: [currentSlot, currentZones, forecastMapRef.current],
        getElevation: [currentSlot, currentZones, forecastMapRef.current],
      },
    });

    const activeIncidentZones = (incidentsRef.current || [])
      .filter(inc => inc.status === 'REPORTED' || inc.status === 'DISPATCHED')
      .map(inc => {
        const z = currentZones.find(item => item.id === inc.zone_id);
        return z && Number.isFinite(Number(z.longitude)) && Number.isFinite(Number(z.latitude))
          ? { ...inc, longitude: Number(z.longitude), latitude: Number(z.latitude) }
          : null;
      })
      .filter(Boolean);

    const pulsePhase = (Math.sin(currentTime * 0.05) + 1) * 0.5;
    const incidentRingLayer = new ScatterplotLayer({
      id: 'gridlock-incident-rings',
      data: activeIncidentZones,
      pickable: false,
      stroked: true,
      filled: false,
      radiusUnits: 'meters',
      getPosition: d => [d.longitude, d.latitude],
      getRadius: () => 260 + pulsePhase * 220,
      getLineColor: d => d.status === 'DISPATCHED' ? [56, 189, 248, Math.round(220 * (1 - pulsePhase * 0.6))] : [244, 63, 94, Math.round(240 * (1 - pulsePhase * 0.6))],
      lineWidthMinPixels: 2.5,
    });

    const tripsLayer = new TripsLayer({
      id: 'gridlock-traffic-trips',
      data: tripsDataRef.current,
      getPath: d => d.path,
      getTimestamps: d => d.timestamps,
      getColor: d => d.color,
      opacity: 0.95,
      widthMinPixels: 2.2,
      capRounded: true,
      jointRounded: true,
      trailLength: 260,
      currentTime,
    });

    return [tripsLayer, incidentRingLayer, columnLayer];
  };

  // Compute bounding box of current zones for auto-fit
  const zoneBounds = useMemo(() => {
    if (!zones || zones.length === 0) return null;
    let minLon = 180, maxLon = -180, minLat = 90, maxLat = -90;
    let valid = false;
    zones.forEach(z => {
      const lon = Number(z.longitude);
      const lat = Number(z.latitude);
      if (!Number.isFinite(lon) || !Number.isFinite(lat)) return;
      valid = true;
      if (lon < minLon) minLon = lon;
      if (lon > maxLon) maxLon = lon;
      if (lat < minLat) minLat = lat;
      if (lat > maxLat) maxLat = lat;
    });
    if (!valid) return null;
    return [
      [minLon - 0.015, minLat - 0.015],
      [maxLon + 0.015, maxLat + 0.015],
    ];
  }, [zones]);

  // Fit bounds helper
  const fitToAllZones = () => {
    const map = mapRef.current;
    if (!map || !zoneBounds) return;
    map.fitBounds(zoneBounds, {
      padding: { top: 70, bottom: 90, left: 320, right: 380 },
      maxZoom: 14,
      duration: 1000,
    });
  };

  // Initialize MapLibre (guarded with WebGL fallback)
  useEffect(() => {
    if (webglFailed || !webglStatus.supported) return;
    if (!mapContainerRef.current || mapRef.current) return;

    // Center around Bangalore by default
    const initialCenter = [77.62, 12.96];

    try {
      const map = new maplibregl.Map({
        container: mapContainerRef.current,
        style: MAP_STYLE_URL,
        center: initialCenter,
        zoom: 12.2,
        pitch: 52,
        bearing: -18,
        minZoom: 10.5,
        maxZoom: 18,
        maxBounds: [
          [77.38, 12.76], // Southwest Bangalore boundary
          [77.88, 13.16], // Northeast Bangalore boundary
        ],
        antialias: true,
        attributionControl: false,
      });

      map.addControl(new maplibregl.NavigationControl({ showCompass: true, showZoom: true }), 'top-right');
      mapRef.current = map;

      map.on('error', (e) => {
        if (e?.error?.message?.includes('WebGL') || e?.statusMessage?.includes('WebGL')) {
          console.warn('MapLibre WebGL runtime error caught, falling back to Tactical 2D Canvas:', e);
          setWebglFailed(true);
        }
      });

      map.on('load', () => {
        setIsMapReady(true);

        // 0. Add 3D Extruded Buildings from OpenFreeMap openmaptiles
        const layers = map.getStyle()?.layers || [];
        const firstSymbolId = layers.find(l => l.type === 'symbol')?.id;
        if (map.getSource('openmaptiles') && !map.getLayer('3d-buildings')) {
          map.addLayer(
            {
              id: '3d-buildings',
              source: 'openmaptiles',
              'source-layer': 'building',
              type: 'fill-extrusion',
              minzoom: 12,
              paint: {
                'fill-extrusion-color': '#162033',
                'fill-extrusion-height': ['coalesce', ['get', 'render_height'], 14],
                'fill-extrusion-base': ['coalesce', ['get', 'render_min_height'], 0],
                'fill-extrusion-opacity': 0.82,
              },
            },
            firstSymbolId
          );
        }

        // 0b. Subtle illuminated arterial road skeleton
        if (map.getSource('openmaptiles') && !map.getLayer('gridlock-road-skeleton')) {
          map.addLayer(
            {
              id: 'gridlock-road-skeleton',
              source: 'openmaptiles',
              'source-layer': 'transportation',
              type: 'line',
              minzoom: 10,
              maxzoom: 20,
              filter: ['match', ['get', 'class'], ['motorway', 'trunk', 'primary', 'secondary'], true, false],
              paint: {
                'line-color': [
                  'match',
                  ['get', 'class'],
                  'motorway', '#38bdf8',
                  'trunk', '#0ea5e9',
                  'primary', '#0284c7',
                  '#1e293b',
                ],
                'line-width': ['interpolate', ['linear'], ['zoom'], 10, 0.5, 14, 1.3],
                'line-opacity': 0.18,
              },
            },
            firstSymbolId
          );
        }

        // 1. Point Source for crisp radar nodes
        map.addSource('zones-points-source', {
          type: 'geojson',
          data: buildZonePointsGeoJSON(),
        });

        // 2. Calibrated Heatmap Source
        map.addSource('heatmap-source', {
          type: 'geojson',
          data: buildHeatmapGeoJSON(),
        });

        // Layer 0: Calibrated Thermal Heatmap (colors match zone congestion severity)
        map.addLayer({
          id: 'zones-heatmap',
          type: 'heatmap',
          source: 'heatmap-source',
          paint: {
            'heatmap-weight': [
              'interpolate',
              ['linear'],
              ['get', 'weight'],
              0, 0.05,
              0.35, 0.22,
              0.55, 0.52,
              0.75, 0.85,
              1.0, 1.0,
            ],
            'heatmap-intensity': ['interpolate', ['linear'], ['zoom'], 9, 0.72, 13, 0.95, 15, 1.1],
            'heatmap-color': [
              'interpolate',
              ['linear'],
              ['heatmap-density'],
              0, 'rgba(0, 0, 0, 0)',
              0.15, 'rgba(34, 197, 94, 0.26)',
              0.42, 'rgba(234, 179, 8, 0.36)',
              0.68, 'rgba(249, 115, 22, 0.48)',
              0.92, 'rgba(220, 38, 38, 0.62)',
            ],
            'heatmap-radius': ['interpolate', ['linear'], ['zoom'], 9, 24, 12, 46, 15, 82],
            'heatmap-opacity': 0.72,
          },
        });

        // Layer 0c: Per-zone thermal aura so each junction radiates its true color without false overlap inflation
        map.addLayer({
          id: 'zones-thermal-aura',
          type: 'circle',
          source: 'zones-points-source',
          paint: {
            'circle-radius': ['interpolate', ['linear'], ['zoom'], 9, 16, 12, 34, 15, 62],
            'circle-color': ['get', 'color'],
            'circle-opacity': 0.24,
            'circle-blur': 0.85,
          },
        });

        // 3. Attach deck.gl 3D Overlay (Hex Columns + Animated Traffic Trails)
        refreshRealRoadsFromTiles();
        map.on('idle', refreshRealRoadsFromTiles);
        map.on('moveend', refreshRealRoadsFromTiles);
        map.on('zoomend', refreshRealRoadsFromTiles);

        const overlay = new MapboxOverlay({
          interleaved: false,
          layers: buildDeckLayers(0),
        });
        map.addControl(overlay);
        deckOverlayRef.current = overlay;

        let t = 0;
        const animate = () => {
          if (!document.hidden && deckOverlayRef.current) {
            t = (t + 1.8) % 400;
            deckOverlayRef.current.setProps({
              layers: buildDeckLayers(t),
            });
          }
          animFrameRef.current = requestAnimationFrame(animate);
        };
        animFrameRef.current = requestAnimationFrame(animate);

        // Layer 3: Radar Node Halo
        map.addLayer({
          id: 'zones-halo',
          type: 'circle',
          source: 'zones-points-source',
          paint: {
            'circle-radius': ['interpolate', ['linear'], ['zoom'], 10, 10, 14, 18],
            'circle-color': ['get', 'color'],
            'circle-opacity': 0.28,
            'circle-blur': 0.4,
          },
        });

        // Layer 4: Crisp Junction Node Dot
        map.addLayer({
          id: 'zones-nodes',
          type: 'circle',
          source: 'zones-points-source',
          paint: {
            'circle-radius': ['interpolate', ['linear'], ['zoom'], 10, 5, 14, 8],
            'circle-color': ['get', 'color'],
            'circle-stroke-width': 2,
            'circle-stroke-color': '#0f172a',
          },
        });

        // Add Zones Polygon Source (invisible hit target)
        map.addSource('zones-source', {
          type: 'geojson',
          data: buildZonesGeoJSON(),
        });

        map.addLayer({
          id: 'zones-fill',
          type: 'fill',
          source: 'zones-source',
          paint: {
            'fill-color': ['get', 'fill_color'],
            'fill-opacity': 0,
          },
        });

        // Mouse Hover & Click Handlers on Radar Nodes
        const handleHover = (e) => {
          if (e.features && e.features.length > 0) {
            const feature = e.features[0];
            const zoneId = feature.properties?.id;
            const matched = zonesRef.current.find(z => Number(z.id) === Number(zoneId));
            if (matched) {
              setHoveredZone({
                ...matched,
                current_congestion_level: feature.properties.congestion_level,
                live_volume: feature.properties.volume,
              });
              setTooltipPos({ x: e.point.x, y: e.point.y });
            }
            map.getCanvas().style.cursor = 'pointer';
          }
        };

        const handleLeave = () => {
          setHoveredZone(null);
          setTooltipPos(null);
          map.getCanvas().style.cursor = '';
        };

        const handleClick = (e) => {
          if (e.features && e.features.length > 0) {
            const zoneId = e.features[0].properties?.id;
            const matched = zonesRef.current.find(z => Number(z.id) === Number(zoneId));
            if (matched) {
              onSelectZone(matched);
            }
          }
        };

        map.on('mousemove', 'zones-nodes', handleHover);
        map.on('mouseleave', 'zones-nodes', handleLeave);
        map.on('click', 'zones-nodes', handleClick);

        map.on('mousemove', 'zones-fill', handleHover);
        map.on('mouseleave', 'zones-fill', handleLeave);
        map.on('click', 'zones-fill', handleClick);

        // Fit map to zones on first load
        if (zoneBounds) {
          map.fitBounds(zoneBounds, {
            padding: { top: 70, bottom: 90, left: 320, right: 380 },
            maxZoom: 14,
            duration: 800,
          });
        }
      });
    } catch (err) {
      console.warn('MapLibre initialization threw WebGL error. Switching to Tactical 2D Canvas fallback:', err);
      setWebglFailed(true);
    }

    return () => {
      if (animFrameRef.current) cancelAnimationFrame(animFrameRef.current);
      markersRef.current.forEach(m => m.remove());
      markersRef.current = [];
      if (mapRef.current) {
        try {
          if (deckOverlayRef.current) {
            mapRef.current.removeControl(deckOverlayRef.current);
            deckOverlayRef.current = null;
          }
          mapRef.current.remove();
        } catch (_) {}
        mapRef.current = null;
      }
    };
  }, [webglFailed, webglStatus.supported]);

  // Update GeoJSON sources and deck.gl overlay whenever zones, slotIndex, or forecastByZoneSlot changes
  useEffect(() => {
    if (webglFailed || !webglStatus.supported) return;
    const map = mapRef.current;
    if (!map || !isMapReady) return;

    const source = map.getSource('zones-source');
    if (source) {
      source.setData(buildZonesGeoJSON());
    }
    const pointsSource = map.getSource('zones-points-source');
    if (pointsSource) {
      pointsSource.setData(buildZonePointsGeoJSON());
    }
    const heatmapSource = map.getSource('heatmap-source');
    if (heatmapSource) {
      heatmapSource.setData(buildHeatmapGeoJSON());
    }
    tripsDataRef.current = buildTrafficTrips();
    if (deckOverlayRef.current) {
      deckOverlayRef.current.setProps({
        layers: buildDeckLayers(0),
      });
    }
  }, [slotIndex, zones, forecastByZoneSlot, isMapReady, webglFailed, webglStatus.supported]);

  // Sync clean junction markers for all Bangalore junctions
  useEffect(() => {
    if (webglFailed || !webglStatus.supported) return;
    const map = mapRef.current;
    if (!map || !isMapReady) return;

    markersRef.current.forEach(m => m.remove());
    markersRef.current = [];

    const scored = zones
      .filter(z => Number.isFinite(Number(z.longitude)) && Number.isFinite(Number(z.latitude)))
      .map(z => ({
        zone: z,
        ...getSlotCongestion(z.current_congestion_level, z.id, slotIndex),
      }));

    scored.forEach(({ zone, level, volume, p10, p90, hasStored }) => {
      const isSelected = selectedZone?.id === zone.id;

      const colors = getCongestionColor(level);
      const el = document.createElement('div');
      el.className = `group cursor-pointer select-none ${isSelected ? 'z-20' : 'hover:z-30'}`;

      el.innerHTML = `
        <div class="px-1.5 py-0.5 rounded-full backdrop-blur-md shadow-lg transition-transform transform hover:scale-105 flex items-center space-x-1 border ${
          isSelected
            ? 'bg-sky-500/95 border-white text-white font-bold ring-2 ring-sky-400/60'
            : 'bg-slate-950/85 border-slate-700/80 text-slate-100 hover:border-slate-400'
        }">
          <span class="w-1.5 h-1.5 rounded-full inline-block shrink-0" style="background-color: ${colors.hex}; box-shadow: 0 0 6px ${colors.hex}"></span>
          <span class="text-[9.5px] font-semibold tracking-tight whitespace-nowrap">${zone.junction_name.split(' ')[0]}</span>
          <span class="text-[9.5px] font-mono font-bold" style="color: ${isSelected ? '#ffffff' : colors.hex}">${Math.round(volume * 100)}%</span>
        </div>
      `;

      el.addEventListener('mouseenter', (e) => {
        const rect = mapContainerRef.current?.getBoundingClientRect();
        if (rect) {
          setHoveredZone({
            ...zone,
            current_congestion_level: level,
            forecast_volume: volume,
            p10,
            p90,
            hasStored,
          });
          setTooltipPos({
            x: e.clientX - rect.left,
            y: e.clientY - rect.top - 14,
          });
        }
      });

      el.addEventListener('mouseleave', () => {
        setHoveredZone(null);
        setTooltipPos(null);
      });

      el.addEventListener('click', (e) => {
        e.stopPropagation();
        onSelectZone(zone);
      });

      const marker = new maplibregl.Marker({ element: el, anchor: 'bottom', offset: [0, -8] })
        .setLngLat([Number(zone.longitude), Number(zone.latitude)])
        .addTo(map);

      markersRef.current.push(marker);
    });
  }, [zones, slotIndex, selectedZone, isMapReady, forecastByZoneSlot, webglFailed, webglStatus.supported]);

  // Fit bounds when zones change if bounds are defined
  useEffect(() => {
    if (webglFailed || !webglStatus.supported) return;
    if (isMapReady && zoneBounds && mapRef.current) {
      fitToAllZones();
    }
  }, [zoneBounds, isMapReady, webglFailed, webglStatus.supported]);

  // Center on selected zone if changed
  useEffect(() => {
    if (webglFailed || !webglStatus.supported) return;
    const map = mapRef.current;
    if (!map || !selectedZone) return;
    const lon = Number(selectedZone.longitude);
    const lat = Number(selectedZone.latitude);
    if (!Number.isFinite(lon) || !Number.isFinite(lat)) return;

    map.flyTo({
      center: [lon, lat],
      zoom: 13.5,
      essential: true,
      duration: 900,
    });
  }, [selectedZone, webglFailed, webglStatus.supported]);

  // If WebGL is not supported or failed to initialize, render the robust 2D Canvas/SVG Map
  if (webglFailed || !webglStatus.supported) {
    return (
      <Tactical2DMap
        zones={zones}
        incidents={incidents}
        selectedZone={selectedZone}
        onSelectZone={onSelectZone}
        slotIndex={slotIndex}
        forecastByZoneSlot={forecastByZoneSlot}
        webglDisabledReason={webglStatus.reason}
      />
    );
  }

  return (
    <div className="relative w-full h-full overflow-hidden bg-slate-950">
      {/* MapLibre Canvas Container */}
      <div ref={mapContainerRef} className="w-full h-full" />

      {/* Subtle Edge Vignette for 3D Command-Center Depth */}
      <div
        className="pointer-events-none absolute inset-0 z-10"
        style={{
          background: 'radial-gradient(circle at center, transparent 58%, rgba(2, 6, 23, 0.72) 100%)',
        }}
      />

      {/* Loading state indicator */}
      {!isMapReady && (
        <div className="absolute inset-0 flex items-center justify-center bg-slate-950/80 backdrop-blur-sm z-30">
          <div className="flex flex-col items-center space-y-3">
            <div className="w-10 h-10 border-2 border-sky-500 border-t-transparent rounded-full animate-spin" />
            <span className="text-sm font-semibold text-slate-300">Initializing Gridlock Map Engine...</span>
          </div>
        </div>
      )}

      {/* Recenter / Fit All Zones & 3D Toggle */}
      <div className="absolute top-4 left-4 z-10 flex items-center space-x-2">
        <button
          onClick={fitToAllZones}
          title="Fit All Zones"
          className="flex items-center space-x-1.5 px-3 py-1.5 rounded-lg bg-slate-900/90 hover:bg-slate-800 text-slate-200 text-xs font-medium border border-slate-700/80 shadow-lg backdrop-blur cursor-pointer transition-all"
        >
          <Maximize2 className="w-3.5 h-3.5 text-sky-400" />
          <span>Fit City View ({zones.length} Zones)</span>
        </button>

        <button
          onClick={() => {
            const next = !is3D;
            setIs3D(next);
            if (mapRef.current) {
              mapRef.current.easeTo({
                pitch: next ? 52 : 0,
                bearing: next ? -18 : 0,
                duration: 700,
              });
            }
          }}
          title="Toggle 3D / 2D Perspective"
          className={`flex items-center space-x-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold border shadow-lg backdrop-blur cursor-pointer transition-all ${
            is3D
              ? 'bg-sky-600/90 hover:bg-sky-500 text-white border-sky-400/50'
              : 'bg-slate-900/90 hover:bg-slate-800 text-slate-300 border-slate-700/80'
          }`}
        >
          <Box className="w-3.5 h-3.5" />
          <span>{is3D ? '3D City' : '2D Flat'}</span>
        </button>
      </div>

      {/* Rich Hover Tooltip */}
      {hoveredZone && tooltipPos && (() => {
        const slotStats = getSlotCongestion(hoveredZone.current_congestion_level, hoveredZone.id, slotIndex);
        const vol = slotStats.volume;
        const level = slotStats.level;
        const zoneIncidents = incidents.filter(i => i.zone_id === hoveredZone.id && (i.status === 'REPORTED' || i.status === 'DISPATCHED')).length;

        return (
          <div
            className="absolute z-30 pointer-events-none transform -translate-x-1/2 -translate-y-full mb-3 w-64 px-3.5 py-2.5 rounded-xl bg-slate-900/95 border border-slate-700/90 shadow-2xl backdrop-blur-md text-xs space-y-1.5"
            style={{ left: `${tooltipPos.x}px`, top: `${tooltipPos.y}px` }}
          >
            <div className="flex items-center justify-between border-b border-slate-800 pb-1.5">
              <span className="font-bold text-white truncate">{hoveredZone.junction_name}</span>
              <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-slate-800 text-sky-400 shrink-0 ml-2">
                {hoveredZone.zone_tier || 'Core City'}
              </span>
            </div>

            <div className="grid grid-cols-2 gap-x-3 gap-y-1 text-[11px]">
              <div className="text-slate-400">{slotStats.hasStored ? 'Forecast:' : 'Zone Baseline:'}</div>
              <div className={`text-right font-semibold ${
                level === 'SEVERE' ? 'text-red-400' :
                level === 'HIGH' ? 'text-orange-400' :
                level === 'MEDIUM' ? 'text-yellow-400' : 'text-emerald-400'
              }`}>
                {level} ({Math.round(vol * 100)}%)
              </div>

              {slotStats.p10 !== null && slotStats.p90 !== null && (
                <>
                  <div className="text-slate-400">P10–P90 Band:</div>
                  <div className="text-right font-mono text-sky-300">
                    {Math.round(slotStats.p10 * 100)}%–{Math.round(slotStats.p90 * 100)}%
                  </div>
                </>
              )}

              <div className="text-slate-400">Zone Capacity:</div>
              <div className="text-right font-mono text-slate-200">{hoveredZone.capacity} veh/hr</div>

              <div className="text-slate-400">Active Alerts:</div>
              <div className={`text-right font-mono font-semibold ${zoneIncidents > 0 ? 'text-rose-400' : 'text-slate-400'}`}>
                {zoneIncidents} incidents
              </div>
            </div>

            <div className="pt-1 border-t border-slate-800/80 text-[10px] text-sky-400 font-medium">
              Click junction for 96-slot forecast & what-if →
            </div>
          </div>
        );
      })()}
    </div>
  );
};
