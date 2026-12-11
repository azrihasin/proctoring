/** A per-frame condition that only counts once it has held continuously for holdMs. */
export class SustainedCondition {
  private since: number | null = null
  private readonly holdMs: number

  constructor(holdMs: number) {
    this.holdMs = holdMs
  }

  /** The condition is true this frame. Returns whether it has now held for holdMs. */
  hold(now: number): boolean {
    if (this.since === null) this.since = now
    return now - this.since >= this.holdMs
  }

  clear(): void {
    this.since = null
  }
}
