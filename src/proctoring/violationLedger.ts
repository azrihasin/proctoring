import { VIOLATION_COOLDOWN_MS, VIOLATION_ENTRY_PADDING_MS } from '@/constants/thresholds'
import { getEpisodeGapMs } from '@/proctoring/violationTypes'
import type { ViolationEntry, ViolationType } from '@/types/proctoring'

/**
 * Bookkeeping for violation episodes. Plain state, no React, so the detection
 * loop and the event handlers share one instance.
 *
 * - An episode is one continuous occurrence of a type. It stays open until the
 *   type has not been seen for its episode gap (see getEpisodeGapMs), so a
 *   flickering detection yields one log, toast, parent message, event and clip.
 * - An entry is the violation record. The active entry is extended while the
 *   detection is on screen and detached when it drops; a detection inside the
 *   same episode reattaches the episode's entry instead of starting a new one.
 */
export class ViolationLedger {
  private entries: ViolationEntry[] = []
  /** Index of each type's active entry. */
  private readonly activeIndex = new Map<ViolationType, number>()
  /** Index of each type's current episode entry, kept across flickers. */
  private readonly episodeIndex = new Map<ViolationType, number>()
  /** Last detection time; the episode closes its gap after this. */
  private readonly lastSeen = new Map<ViolationType, number>()
  /** Last log + /event time, throttled to VIOLATION_COOLDOWN_MS. */
  private readonly lastLoggedAt = new Map<ViolationType, number>()
  /** Types that already recorded a clip in their current episode. */
  private readonly episodeClips = new Set<ViolationType>()

  /** Forgets everything (exam start, stop). */
  reset(): void {
    this.entries = []
    this.activeIndex.clear()
    this.episodeIndex.clear()
    this.lastSeen.clear()
    this.lastLoggedAt.clear()
    this.episodeClips.clear()
  }

  markSeen(type: ViolationType, now: number): void {
    this.lastSeen.set(type, now)
  }

  isEpisodeOpen(type: ViolationType): boolean {
    return this.lastSeen.has(type)
  }

  /** Time until the episode closes, or null if it is closed. */
  episodeRemainingMs(type: ViolationType, now: number): number | null {
    const seen = this.lastSeen.get(type)
    if (seen === undefined) return null
    return Math.max(0, getEpisodeGapMs(type) - (now - seen))
  }

  /**
   * Closes every episode (all types) absent for longer than its gap, and clears
   * its cooldowns, so the next occurrence is logged, sent and recorded again.
   */
  sweep(now: number): void {
    for (const [type, seen] of this.lastSeen) {
      if (now - seen <= getEpisodeGapMs(type)) continue
      this.lastLoggedAt.delete(type)
      this.episodeClips.delete(type)
      this.lastSeen.delete(type)
      this.episodeIndex.delete(type)
      // wrong_face keeps its entry attached across match/mismatch flips until now.
      if (type === 'wrong_face') this.activeIndex.delete(type)
    }
  }

  /**
   * Opens or extends the entry for this type.
   * @returns true if this starts a new episode; only then is the violation notified.
   */
  open(type: ViolationType, score: number | undefined, now: number): boolean {
    // The episode is still open (the detection only flickered off): reattach its entry.
    if (!this.activeIndex.has(type)) {
      const episodeIdx = this.episodeIndex.get(type)
      if (episodeIdx !== undefined) this.activeIndex.set(type, episodeIdx)
    }

    const startsNewEpisode = !this.activeIndex.has(type)
    const activeIdx = this.activeIndex.get(type)
    if (activeIdx !== undefined && this.entries[activeIdx]?.type === type) {
      this.extendEntry(activeIdx, now, score)
      return false
    }

    this.entries.push({
      type,
      violationTime: new Date(now),
      startTime: new Date(now - VIOLATION_ENTRY_PADDING_MS),
      endTime: new Date(now + VIOLATION_ENTRY_PADDING_MS),
      score,
    })
    const idx = this.entries.length - 1
    this.activeIndex.set(type, idx)
    // A stale reattach (entry gone) gets a fresh entry but keeps the episode.
    if (startsNewEpisode) this.episodeIndex.set(type, idx)
    return startsNewEpisode
  }

  /**
   * The detection dropped: extend the active entry once and detach it. The episode stays open.
   * @returns whether there was an active entry
   */
  end(type: ViolationType, now: number): boolean {
    const idx = this.activeIndex.get(type)
    if (idx === undefined) return false
    if (this.entries[idx]?.type === type) this.extendEntry(idx, now)
    this.activeIndex.delete(type)
    return true
  }

  /** Extends the active entry, if any, and keeps it attached. */
  extend(type: ViolationType, now: number, score?: number): void {
    const idx = this.activeIndex.get(type)
    if (idx !== undefined && this.entries[idx]?.type === type) this.extendEntry(idx, now, score)
  }

  /** Claims this type's log + /event slot; false while inside VIOLATION_COOLDOWN_MS. */
  claimLogSlot(type: ViolationType, now: number): boolean {
    const last = this.lastLoggedAt.get(type) ?? 0
    if (last > 0 && now - last < VIOLATION_COOLDOWN_MS) return false
    this.lastLoggedAt.set(type, now)
    return true
  }

  hasEpisodeClip(type: ViolationType): boolean {
    return this.episodeClips.has(type)
  }

  markEpisodeClip(type: ViolationType): void {
    this.episodeClips.add(type)
  }

  private extendEntry(idx: number, now: number, score?: number): void {
    const entry = this.entries[idx]
    this.entries[idx] = {
      ...entry,
      endTime: new Date(now + VIOLATION_ENTRY_PADDING_MS),
      score: score !== undefined ? score : entry.score,
    }
  }
}
