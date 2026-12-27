/** Playback position is an estimate: variable-frame-rate media may differ. */
export function estimateVideoFrame(time: number, duration: number, frameCount: number | null | undefined): number | null {
  if (!Number.isFinite(time) || !Number.isFinite(duration) || duration <= 0 || !frameCount || frameCount < 1) return null
  return Math.min(frameCount - 1, Math.max(0, Math.floor(time / duration * frameCount)))
}
