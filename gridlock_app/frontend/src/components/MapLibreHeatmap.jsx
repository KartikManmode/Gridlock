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

  // Build dense city-wide heatmap points so the thermal glow covers all of Bangalore organically
  const buildHeatmapGeoJSON = () => {
    const currentZones = zonesRef.current;
    const currentSlot = slotIndexRef.current;
    const features = [];

    const spreadOffsets = [
      [0, 0, 1.0],
      [0.012, 0.006, 0.72],
      [-0.012, -0.006, 0.72],
      [0.006, -0.012, 0.65],
      [-0.006, 0.012, 0.65],
      [0.018, -0.005, 0.45],
      [-0.018, 0.005, 0.45],
    ];

    currentZones.forEach(zone => {
      const lon = Number(zone.longitude);
      const lat = Number(zone.latitude);
      if (!Number.isFinite(lon) || !Number.isFinite(lat)) return;
      const { volume } = getSlotCongestion(zone.current_congestion_level, zone.id, currentSlot);
      spreadOffsets.forEach(([dLon, dLat, factor]) => {
        features.push({
          type: 'Feature',
          geometry: {
            type: 'Point',
            coordinates: [lon + dLon, lat + dLat],
          },
          properties: {
            weight: parseFloat((volume * factor).toFixed(3)),
          },
        });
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
        filter: ['match', ['get', 'class'], ['motorway', 'trunk', 'primary', 'secondary', 'tertiary', 'minor', 'service'], true, false],
      });

      const currentZones = zonesRef.current;
      const cache = roadCacheRef.current;

      // Wide Greater Bangalore city bounding box
      const MIN_LON = 77.38, MAX_LON = 77.86;
      const MIN_LAT = 12.74, MAX_LAT = 13.18;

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

          // Strictly keep roads inside Bangalore
          if (lon < MIN_LON || lon > MAX_LON || lat < MIN_LAT || lat > MAX_LAT) continue;

          const key = `${lon.toFixed(4)},${lat.toFixed(4)},${coords.length}`;
          if (cache.has(key)) continue;

          // Find nearest junction in Bangalore
          let nearest = currentZones[0];
          let minDist = Infinity;
          for (const z of currentZones) {
            const dLon = z.longitude - lon;
            const dLat = z.latitude - lat;
            const dist = dLon * dLon + dLat * dLat;
            if (dist < minDist) {
              minDist = dist;
              nearest = z;
            }
          }

          const roadClass = f.properties?.class || 'minor';
          const priority = roadClass === 'motorway' ? 0 : roadClass === 'trunk' ? 1 : roadClass === 'primary' ? 2 : roadClass === 'secondary' ? 3 : roadClass === 'tertiary' ? 4 : 5;

          cache.set(key, {
            coords,
            mid,
            roadClass,
            nearestZoneId: nearest?.id || 1,
            nearestBaseLevel: nearest?.current_congestion_level || 'MEDIUM',
            dist: minDist,
            priority,
          });
        }
      }

      // Spatially bucket roads across a 12x12 Greater Bangalore grid for dense, city-wide coverage
      if (cache.size > 0) {
        const GRID_N = 12;
        const MAX_PER_CELL = 350;
        const buckets = new Map();

        for (const road of cache.values()) {
          const [lon, lat] = road.mid;
          const gx = Math.min(GRID_N - 1, Math.max(0, Math.floor(((lon - MIN_LON) / (MAX_LON - MIN_LON)) * GRID_N)));
          const gy = Math.min(GRID_N - 1, Math.max(0, Math.floor(((lat - MIN_LAT) / (MAX_LAT - MIN_LAT)) * GRID_N)));
          const cellKey = `${gx},${gy}`;
          if (!buckets.has(cellKey)) buckets.set(cellKey, []);
          buckets.get(cellKey).push(road);
        }

        const balanced = [];
        for (const cellRoads of buckets.values()) {
          cellRoads.sort((a, b) => a.priority - b.priority);
          balanced.push(...cellRoads.slice(0, MAX_PER_CELL));
        }

        realRoadsRef.current = balanced.slice(0, 20000);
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
      getFillColor: d => [...d.color, 175],
      getLineColor: d => [...d.color, 240],
      lineWidthMinPixels: 1.5,
      getElevation: d => 18 + d.volume * 95,
      material: {
        ambient: 0.7,
        diffuse: 0.65,
        shininess: 64,
      },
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
        getFillColor: [currentSlot, currentZones],
        getElevation: [currentSlot, currentZones],
      },
    });

    const activeIncidentZones = (incidentsRef.current || [])
      .filter(inc => inc.status !== 'RESOLVED')
      .map(inc => {
        const z = currentZones.find(item => item.id === inc.zone_id);
        return z ? { ...inc, longitude: z.longitude, latitude: z.latitude } : null;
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
    zones.forEach(z => {
      if (z.longitude < minLon) minLon = z.longitude;
      if (z.longitude > maxLon) maxLon = z.longitude;
      if (z.latitude < minLat) minLat = z.latitude;
      if (z.latitude > maxLat) maxLat = z.latitude;
    });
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

        // 0b. Permanent subtle illuminated road skeleton across all zoom levels (including minor streets)
        if (map.getSource('openmaptiles') && !map.getLayer('gridlock-road-skeleton')) {
          map.addLayer(
            {
              id: 'gridlock-road-skeleton',
              source: 'openmaptiles',
              'source-layer': 'transportation',
              type: 'line',
              minzoom: 9,
              maxzoom: 20,
              filter: ['match', ['get', 'class'], ['motorway', 'trunk', 'primary', 'secondary', 'tertiary', 'minor'], true, false],
              paint: {
                'line-color': [
                  'match',
                  ['get', 'class'],
                  'motorway', '#38bdf8',
                  'trunk', '#0ea5e9',
                  'primary', '#0284c7',
                  'secondary', '#0369a1',
                  '#1e293b',
                ],
                'line-width': ['interpolate', ['linear'], ['zoom'], 10, 0.7, 14, 1.6],
                'line-opacity': 0.35,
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

        // 2. Dense Heatmap Source
        map.addSource('heatmap-source', {
          type: 'geojson',
          data: buildHeatmapGeoJSON(),
        });

        // Layer 0: Subtle City-Wide Thermal Heatmap Glow
        map.addLayer({
          id: 'zones-heatmap',
          type: 'heatmap',
          source: 'heatmap-source',
          paint: {
            'heatmap-weight': ['interpolate', ['linear'], ['get', 'weight'], 0, 0.15, 1, 1.2],
            'heatmap-intensity': ['interpolate', ['linear'], ['zoom'], 9, 1.0, 14, 1.6],
            'heatmap-color': [
              'interpolate',
              ['linear'],
              ['heatmap-density'],
              0, 'rgba(0, 0, 0, 0)',
              0.2, 'rgba(34, 197, 94, 0.20)',
              0.45, 'rgba(234, 179, 8, 0.32)',
              0.7, 'rgba(249, 115, 22, 0.45)',
              0.95, 'rgba(220, 38, 38, 0.60)',
            ],
            'heatmap-radius': ['interpolate', ['linear'], ['zoom'], 9, 38, 12, 70, 15, 110],
            'heatmap-opacity': 0.58,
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
          t = (t + 1.8) % 400;
          if (deckOverlayRef.current) {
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
            const matched = zonesRef.current.find(z => z.id === zoneId);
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
            const matched = zonesRef.current.find(z => z.id === zoneId);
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

  // Update GeoJSON sources whenever zones or slotIndex changes
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !map.isStyleLoaded()) return;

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
  }, [slotIndex, zones, forecastByZoneSlot, isMapReady]);

  // Sync clean junction markers for all Bangalore junctions
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !isMapReady) return;

    markersRef.current.forEach(m => m.remove());
    markersRef.current = [];

    const scored = zones.map(z => ({
      zone: z,
      ...getSlotCongestion(z.current_congestion_level, z.id, slotIndex),
    }));

    scored.forEach(({ zone, level, volume, p10, p90, hasStored }) => {
      const isSelected = selectedZone?.id === zone.id;

      const colors = getCongestionColor(level);
      const el = document.createElement('div');
      el.className = 'group cursor-pointer select-none';

      el.innerHTML = `
        <div class="px-2 py-0.5 rounded-full backdrop-blur-md shadow-xl transition-transform transform hover:scale-105 flex items-center space-x-1.5 border ${
          isSelected
            ? 'bg-sky-500/95 border-white text-white font-bold ring-2 ring-sky-400/60'
            : 'bg-slate-950/85 border-slate-700/80 text-slate-100 hover:border-slate-400'
        }">
          <span class="w-2 h-2 rounded-full inline-block" style="background-color: ${colors.hex}; box-shadow: 0 0 8px ${colors.hex}"></span>
          <span class="text-[10px] font-semibold tracking-tight whitespace-nowrap">${zone.junction_name.split(' ')[0]}</span>
          <span class="text-[10px] font-mono font-bold" style="color: ${isSelected ? '#ffffff' : colors.hex}">${Math.round(volume * 100)}%</span>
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
        .setLngLat([zone.longitude, zone.latitude])
        .addTo(map);

      markersRef.current.push(marker);
    });
  }, [zones, slotIndex, selectedZone, isMapReady, forecastByZoneSlot]);

  // Fit bounds when zones change if bounds are defined
  useEffect(() => {
    if (isMapReady && zoneBounds && mapRef.current) {
      fitToAllZones();
    }
  }, [zoneBounds, isMapReady]);

  // Center on selected zone if changed
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !selectedZone) return;

    map.flyTo({
      center: [selectedZone.longitude, selectedZone.latitude],
      zoom: 13.5,
      essential: true,
      duration: 900,
    });
  }, [selectedZone]);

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
            <div className="w-10 h-10 border-3 border-sky-500 border-t-transparent rounded-full animate-spin" />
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
        const vol = hoveredZone.forecast_volume ?? slotStats.volume;
        const zoneIncidents = incidents.filter(i => i.zone_id === hoveredZone.id && i.status !== 'RESOLVED').length;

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
                hoveredZone.current_congestion_level === 'SEVERE' ? 'text-red-400' :
                hoveredZone.current_congestion_level === 'HIGH' ? 'text-orange-400' :
                hoveredZone.current_congestion_level === 'MEDIUM' ? 'text-yellow-400' : 'text-emerald-400'
              }`}>
                {hoveredZone.current_congestion_level} ({Math.round(vol * 100)}%)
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
