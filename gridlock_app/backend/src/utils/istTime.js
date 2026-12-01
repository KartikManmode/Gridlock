const IST_OFFSET_MS = 5.5 * 60 * 60 * 1000;
const DAY_MS = 24 * 60 * 60 * 1000;

/**
 * Convert a JS Date into Asia/Kolkata wall-clock components and
 * the floored 15-minute ISO 8601 timestamp string (+05:30).
 */
export function toIstSlot(date = new Date()) {
  const istWall = new Date(date.getTime() + IST_OFFSET_MS);
  const year = istWall.getUTCFullYear();
  const month = istWall.getUTCMonth() + 1;
  const day = istWall.getUTCDate();
  const hour = istWall.getUTCHours();
  const minute = Math.floor(istWall.getUTCMinutes() / 15) * 15;
  const dow = istWall.getUTCDay(); // 0=Sun..6=Sat

  const pad = (n) => String(n).padStart(2, '0');
  const dateStr = `${year}-${pad(month)}-${pad(day)}`;
  const hhmm = `${pad(hour)}:${pad(minute)}`;
  const slotIso = `${dateStr}T${hhmm}:00+05:30`;
  const slotOfDay = hour * 4 + Math.floor(minute / 15);
  return { year, month, day, hour, minute, dow, dateStr, hhmm, slotOfDay, slotIso };
}

/**
 * Return the UTC ISO start (00:00 IST) and end (23:45 IST) bounds for YYYY-MM-DD.
 */
export function istDateBoundsUtc(dateStr) {
  const startIst = new Date(`${dateStr}T00:00:00+05:30`);
  if (Number.isNaN(startIst.getTime())) {
    throw new Error(`Invalid IST date '${dateStr}'; expected YYYY-MM-DD.`);
  }
  const endIst = new Date(startIst.getTime() + 95 * 15 * 60 * 1000);
  return {
    startIst,
    endIst,
    startUtcIso: startIst.toISOString(),
    endUtcIso: endIst.toISOString(),
  };
}

export function addDaysIstDateStr(dateStr, deltaDays) {
  const dt = new Date(`${dateStr}T00:00:00+05:30`);
  const shifted = new Date(dt.getTime() + deltaDays * DAY_MS);
  return toIstSlot(shifted).dateStr;
}
