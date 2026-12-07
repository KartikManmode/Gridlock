import { useEffect, useMemo, useRef, useState } from 'react';
import { Search, X, MapPin } from 'lucide-react';
import { getCongestionColor } from '../utils/geohash';

export const ZoneSearchBar = ({ zones, onSelectZone }) => {
  const [query, setQuery] = useState('');
  const [isOpen, setIsOpen] = useState(false);
  const inputRef = useRef(null);
  const containerRef = useRef(null);

  // Focus search with '/' shortcut and close on Escape / outside click
  useEffect(() => {
    const handleKeyDown = (e) => {
      if (
        e.key === '/' &&
        document.activeElement?.tagName !== 'INPUT' &&
        document.activeElement?.tagName !== 'TEXTAREA' &&
        document.activeElement?.tagName !== 'SELECT'
      ) {
        e.preventDefault();
        inputRef.current?.focus();
        setIsOpen(true);
      } else if (e.key === 'Escape') {
        setIsOpen(false);
        inputRef.current?.blur();
      }
    };

    const handleClickOutside = (e) => {
      if (containerRef.current && !containerRef.current.contains(e.target)) {
        setIsOpen(false);
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    document.addEventListener('mousedown', handleClickOutside);
    return () => {
      window.removeEventListener('keydown', handleKeyDown);
      document.removeEventListener('mousedown', handleClickOutside);
    };
  }, []);

  const matches = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return zones.slice(0, 7);
    return zones
      .filter(
        (z) =>
          z.junction_name.toLowerCase().includes(q) ||
          (z.geohash || '').toLowerCase().includes(q) ||
          (z.zone_tier || '').toLowerCase().includes(q)
      )
      .slice(0, 8);
  }, [zones, query]);

  const handleSelect = (zone) => {
    onSelectZone(zone);
    setQuery(zone.junction_name);
    setIsOpen(false);
  };

  return (
    <div
      ref={containerRef}
      className="absolute top-4 left-1/2 -translate-x-1/2 z-20 w-72 sm:w-80"
    >
      {/* Search Pill */}
      <div className="flex items-center px-3.5 py-2 rounded-xl bg-slate-950/80 border border-white/10 shadow-[0_8px_28px_rgba(0,0,0,0.55)] backdrop-blur-xl focus-within:border-sky-500/60 transition-colors">
        <Search className="w-4 h-4 text-sky-400 shrink-0 mr-2.5" />
        <input
          ref={inputRef}
          type="text"
          value={query}
          onFocus={() => setIsOpen(true)}
          onChange={(e) => {
            setQuery(e.target.value);
            setIsOpen(true);
          }}
          placeholder="Search junction or geohash..."
          className="w-full bg-transparent text-xs text-slate-100 placeholder-slate-400 focus:outline-none"
        />
        {query ? (
          <button
            type="button"
            onClick={() => {
              setQuery('');
              inputRef.current?.focus();
            }}
            className="p-0.5 text-slate-400 hover:text-white cursor-pointer"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        ) : (
          <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-slate-800/90 text-slate-400 border border-slate-700/70">
            /
          </span>
        )}
      </div>

      {/* Results Dropdown */}
      {isOpen && (
        <div className="mt-1.5 rounded-xl bg-slate-950/90 border border-white/10 shadow-2xl backdrop-blur-xl overflow-hidden max-h-64 overflow-y-auto">
          {matches.length === 0 ? (
            <div className="px-4 py-3 text-xs text-slate-400 text-center">
              No matching junction found.
            </div>
          ) : (
            matches.map((z) => {
              const colors = getCongestionColor(z.current_congestion_level);
              return (
                <button
                  key={z.id}
                  type="button"
                  onClick={() => handleSelect(z)}
                  className="w-full px-3.5 py-2.5 flex items-center justify-between text-left hover:bg-slate-800/70 border-b border-slate-800/60 last:border-b-0 transition-colors cursor-pointer"
                >
                  <div className="flex items-center space-x-2.5 min-w-0">
                    <MapPin className="w-3.5 h-3.5 text-sky-400 shrink-0" />
                    <div className="truncate">
                      <div className="text-xs font-semibold text-white truncate">
                        {z.junction_name}
                      </div>
                      <div className="text-[10px] text-slate-400 flex items-center space-x-1.5">
                        <span className="font-mono text-sky-400/90">{z.geohash}</span>
                        <span>•</span>
                        <span>{z.zone_tier || 'Core City'}</span>
                      </div>
                    </div>
                  </div>
                  <span
                    className="text-[9px] font-bold px-1.5 py-0.5 rounded border uppercase shrink-0 ml-2"
                    style={{
                      color: colors.hex,
                      borderColor: `${colors.hex}55`,
                      backgroundColor: `${colors.hex}18`,
                    }}
                  >
                    {z.current_congestion_level}
                  </span>
                </button>
              );
            })
          )}
        </div>
      )}
    </div>
  );
};
