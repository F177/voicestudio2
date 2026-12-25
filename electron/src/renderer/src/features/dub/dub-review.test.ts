import { describe, expect, it } from 'vitest';
import type { DubSegment } from './dub-session';
import { dubSuspicions, isLineReviewed, nextLineToReview, reviewProgress } from './dub-review';

const line = (id: string, extra: Partial<DubSegment> = {}): DubSegment => ({
  id,
  start: 0,
  end: 1,
  text: id,
  text_original: id,
  ...extra,
});

describe('dub review (#3129)', () => {
  it('counts each pass separately', () => {
    const segments = [
      line('a', { review: { transcript: true } }),
      line('b', { review: { transcript: true, dub: true } }),
      line('c'),
    ];
    expect(reviewProgress(segments, 'transcript')).toEqual({ done: 2, total: 3 });
    expect(reviewProgress(segments, 'dub')).toEqual({ done: 1, total: 3 });
    expect(isLineReviewed(segments[0], 'dub')).toBe(false);
  });

  it('names why a dubbed line deserves a listen', () => {
    expect(dubSuspicions(line('a'))).toEqual([]);
    expect(dubSuspicions(line('a', { translate_degraded: 'fallback' }))).toEqual(['translation']);
    expect(
      dubSuspicions(
        line('a', {
          plan: { status: 'impossible', est_dur_s: 4, available_s: 2, est_overrun_s: 2 },
        }),
      ),
    ).toEqual(['timing']);
    expect(dubSuspicions(line('a', { fit_status: { status: 'fits', audio_rate: 1.3 } }))).toEqual([
      'speed',
    ]);
    expect(dubSuspicions(line('a', { fit_status: { status: 'fits', audio_rate: 1.1 } }))).toEqual(
      [],
    );
    expect(dubSuspicions(line('a', { qc_flagged: true }))).toEqual(['recognition']);
  });

  it('walks to the next unreviewed line, wrapping, and stops when all are done', () => {
    const segments = [
      line('a', { review: { transcript: true } }),
      line('b'),
      line('c', { review: { transcript: true } }),
      line('d'),
    ];
    expect(nextLineToReview(segments, 'transcript', null)).toBe('b');
    expect(nextLineToReview(segments, 'transcript', 'b')).toBe('d');
    expect(nextLineToReview(segments, 'transcript', 'd')).toBe('b');
    const done = segments.map((s) => ({ ...s, review: { transcript: true } }));
    expect(nextLineToReview(done, 'transcript', 'a')).toBeNull();
  });

  it('puts suspicious lines first in the dub pass', () => {
    const segments = [line('a'), line('b'), line('c', { qc_flagged: true })];
    expect(nextLineToReview(segments, 'dub', null)).toBe('c');
    expect(nextLineToReview(segments, 'transcript', null)).toBe('a');
    const checked = segments.map((s) => (s.id === 'c' ? { ...s, review: { dub: true } } : s));
    expect(nextLineToReview(checked, 'dub', 'c')).toBe('a');
  });
});
