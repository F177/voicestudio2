import type { DubSegment } from './dub-session';
import { getDubTranslationError } from './transcript-issues';

/**
 * Dub review (#3129): the user checks the automatic work line by line in two
 * passes — the transcript (where lines break, who speaks them) before the dub,
 * and the dubbed audio after it. Review is guided, never required.
 */
export type DubReviewStage = 'transcript' | 'dub';

export type DubSuspicion = 'translation' | 'timing' | 'speed' | 'recognition';

/** Rendered faster than this reads as rushed. */
const RUSHED_RATE = 1.25;

export function isLineReviewed(segment: DubSegment, stage: DubReviewStage): boolean {
  return segment.review?.[stage] === true;
}

export function reviewProgress(segments: readonly DubSegment[], stage: DubReviewStage) {
  const done = segments.filter((segment) => isLineReviewed(segment, stage)).length;
  return { done, total: segments.length };
}

/**
 * Why a dubbed line deserves a listen first: the signals the pipeline already
 * measures (translation failures, lines that do not fit their slot, lines
 * sped up to fit, speech recognition that disagrees with the text).
 */
export function dubSuspicions(segment: DubSegment, language?: string): DubSuspicion[] {
  const reasons: DubSuspicion[] = [];
  if (getDubTranslationError(segment, language) || segment.translate_degraded) {
    reasons.push('translation');
  }
  if (
    segment.plan?.status === 'impossible' ||
    segment.plan?.status === 'tight' ||
    segment.fit_status?.status === 'overflows'
  ) {
    reasons.push('timing');
  }
  const rate = segment.fit_status?.audio_rate ?? segment.rate_ratio;
  if (typeof rate === 'number' && rate >= RUSHED_RATE) reasons.push('speed');
  if (segment.qc_flagged) reasons.push('recognition');
  return reasons;
}

/**
 * The next line to review after `selectedId`, wrapping around. In the dub
 * pass, unreviewed suspicious lines come before the other unreviewed ones.
 */
export function nextLineToReview(
  segments: readonly DubSegment[],
  stage: DubReviewStage,
  selectedId: string | null,
  language?: string,
): string | null {
  const start = segments.findIndex((segment) => segment.id === selectedId);
  const order = segments.map((_, offset) => (start + 1 + offset) % segments.length);
  const pending = order.filter((index) => !isLineReviewed(segments[index], stage));
  if (!pending.length) return null;
  if (stage === 'dub') {
    const suspicious = pending.find((index) => dubSuspicions(segments[index], language).length);
    if (suspicious !== undefined) return segments[suspicious].id;
  }
  return segments[pending[0]].id;
}
