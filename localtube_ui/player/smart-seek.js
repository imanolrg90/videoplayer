const BUCKETS = 100;
const QUICK_SKIP_MS = 8_000;
const MEMORY_MS = 120_000;

export function createSmartSeek() {
  let lastJump = null;
  let skips = [];
  let visited = [];

  return (duration, position, heat, now = performance.now(), cheerBins = null) => {
    if (!Number.isFinite(duration) || duration <= 0.1 || !Number.isFinite(position)) return null;

    skips = skips.filter(skip => now - skip.at < MEMORY_MS);
    if (lastJump !== null && now - lastJump < QUICK_SKIP_MS) {
      skips.push({ at: now, fraction: Math.max(0, Math.min(1, position / duration)) });
      if (skips.length > 32) skips.shift();
    }
    lastJump = now;

    const gap = Math.min(12, duration * 0.05);
    const lookAhead = Math.min(5, Math.max(1, Math.ceil(8 * BUCKETS / duration)));
    const latest = duration - Math.min(8, duration * 0.08);
    const candidates = [];
    for (let i = 0; i < BUCKETS; i++) {
      const fraction = (i + 0.5) / BUCKETS;
      const t = duration * fraction;
      const distance = Math.abs(t - position);
      if (distance < gap || t > latest) continue;

      const end = Math.min(BUCKETS, i + lookAhead);
      let following = 0;
      for (let j = i; j < end; j++) following += heat[j] || 0;
      const rejection = skips.reduce((sum, skip) => {
        const distance = Math.abs(fraction - skip.fraction);
        const proximity = Math.max(0, Math.min(1, (0.18 - distance) / 0.09));
        return sum + proximity * (1 - (now - skip.at) / MEMORY_MS);
      }, 0);
      candidates.push({ t, bucket: i, views: heat[i] || 0, following: following / (end - i), distance, rejection });
    }

    const isFresh = mark => visited.every(t => Math.abs(mark.t - t) >= gap);
    if (cheerBins) {
      const mode = Math.random();
      if (mode >= 0.5 && mode < 0.75) {
        const t = Math.random() * duration;
        visited.push(t);
        return { t, kind: "random" };
      }
      if (mode < 0.5) {
        let pool = candidates.filter(mark => mark.rejection < 1.5 && isFresh(mark) && cheerBins[mark.bucket] > 0);
        if (!pool.length) pool = candidates.filter(mark => mark.rejection < 1.5 && cheerBins[mark.bucket] > 0);
        const weight = pool.reduce((sum, mark) => sum + cheerBins[mark.bucket], 0);
        if (weight) {
          let pick = Math.random() * weight;
          const next = pool.find(mark => (pick -= cheerBins[mark.bucket]) < 0);
          next.t = duration * (next.bucket + Math.random()) / BUCKETS;
          next.kind = "cheer";
          visited.push(next.t);
          return next;
        }
      }
    }
    // One skip is only a tie-breaker; repeated quick skips can outweigh an unwatched bucket.
    candidates.sort((a, b) => Number(a.rejection >= 1.5) - Number(b.rejection >= 1.5) ||
      a.views - b.views || a.rejection - b.rejection || a.following - b.following || b.distance - a.distance);
    let next = candidates.find(mark => mark.rejection < 1.5 && isFresh(mark));
    if (!next) {
      next = candidates.find(mark => mark.rejection < 1.5);
      if (next) visited = [];
      else next = candidates.find(isFresh);
    }
    if (!next && candidates.length) {
      visited = [];
      next = candidates[0];
    }
    if (next) visited.push(next.t);
    return next ?? null;
  };
}
