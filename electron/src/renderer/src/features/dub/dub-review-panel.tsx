import { useState } from 'react';
import {
  CheckCircle2Icon,
  CircleIcon,
  ChevronRightIcon,
  Layers3Icon,
  LoaderCircleIcon,
  PlayIcon,
  XIcon,
} from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { Button } from '@/components/ui/button';
import { apiPath, describeError } from '@/lib/api/client';
import { cn } from '@/lib/utils';
import type { DubSegment } from './dub-session';
import {
  dubSuspicions,
  isLineReviewed,
  nextLineToReview,
  reviewProgress,
  type DubReviewStage,
} from './dub-review';

export interface DubTake {
  seed: number;
  url: string;
  duration: number;
  tail_cut_s?: number;
}

/** Review pass switch, progress and "next line to review" (#3129). */
export function DubReviewBar({
  stage,
  onStage,
  canReviewDub,
  segments,
  language,
  selectedId,
  disabled,
  onSelect,
}: {
  stage: DubReviewStage;
  onStage: (stage: DubReviewStage) => void;
  canReviewDub: boolean;
  segments: DubSegment[];
  language?: string;
  selectedId: string | null;
  disabled: boolean;
  onSelect: (id: string) => void;
}) {
  const { t } = useTranslation();
  const { done, total } = reviewProgress(segments, stage);
  const suspicious =
    stage === 'dub'
      ? segments.filter(
          (segment) =>
            !isLineReviewed(segment, 'dub') && dubSuspicions(segment, language).length > 0,
        ).length
      : 0;
  const next = nextLineToReview(segments, stage, selectedId, language);
  return (
    <div
      role="group"
      aria-label={t('dubReview.title')}
      className="flex min-w-0 flex-wrap items-center gap-1.5 border-t border-border/50 bg-muted/10 px-2.5 py-1.5"
    >
      <span className="mr-1 text-xs font-medium">{t('dubReview.title')}</span>
      <div className="flex gap-0.5 rounded-md bg-background/40 p-0.5">
        <Button
          size="xs"
          variant={stage === 'transcript' ? 'secondary' : 'ghost'}
          aria-pressed={stage === 'transcript'}
          onClick={() => onStage('transcript')}
        >
          {t('dubReview.stageTranscript')}
        </Button>
        <Button
          size="xs"
          variant={stage === 'dub' ? 'secondary' : 'ghost'}
          aria-pressed={stage === 'dub'}
          disabled={!canReviewDub}
          title={canReviewDub ? undefined : t('dubReview.dubNotReady')}
          onClick={() => onStage('dub')}
        >
          {t('dubReview.stageDub')}
        </Button>
      </div>
      <span role="status" className="text-xs tabular-nums text-muted-foreground">
        {t('dubReview.progress', { done, total })}
        {suspicious > 0 && ` · ${t('dubReview.suspiciousCount', { count: suspicious })}`}
      </span>
      <Button
        size="xs"
        variant="ghost"
        className="ml-auto"
        disabled={disabled || !next}
        onClick={() => next && onSelect(next)}
      >
        {next ? t('dubReview.next') : t('dubReview.allDone')}
        {next && <ChevronRightIcon />}
      </Button>
    </div>
  );
}

/** One line's review controls: listen, (dub pass) pick a take, mark reviewed. */
export function DubLineReview({
  segment,
  stage,
  language,
  disabled,
  canTake,
  onPlayOriginal,
  onPlayDub,
  onRequestTakes,
  onUseTake,
  onReviewed,
}: {
  segment: DubSegment;
  stage: DubReviewStage;
  language?: string;
  disabled: boolean;
  canTake: boolean;
  onPlayOriginal: () => void;
  onPlayDub: () => void;
  onRequestTakes: () => Promise<DubTake[]>;
  onUseTake: (take: DubTake) => void;
  onReviewed: (reviewed: boolean) => void;
}) {
  const { t } = useTranslation();
  const [takes, setTakes] = useState<DubTake[] | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const reviewed = isLineReviewed(segment, stage);
  const reasons = stage === 'dub' ? dubSuspicions(segment, language) : [];

  const requestTakes = async () => {
    setLoading(true);
    setError(null);
    try {
      setTakes(await onRequestTakes());
    } catch (err) {
      setError(describeError(err));
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="mt-1 space-y-1.5">
      <div className="flex min-w-0 flex-wrap items-center gap-1">
        <Button size="xs" variant="ghost" disabled={disabled} onClick={onPlayOriginal}>
          <PlayIcon />
          {t('dubReview.playOriginal')}
        </Button>
        {stage === 'dub' && (
          <>
            <Button size="xs" variant="ghost" disabled={disabled} onClick={onPlayDub}>
              <PlayIcon />
              {t('dubReview.playDub')}
            </Button>
            <Button
              size="xs"
              variant="ghost"
              disabled={disabled || loading || !canTake}
              title={canTake ? undefined : t('dubReview.takesUnavailable')}
              onClick={() => void requestTakes()}
            >
              {loading ? (
                <LoaderCircleIcon
                  className="animate-spin motion-reduce:animate-none"
                  aria-label={t('common.loading')}
                />
              ) : (
                <Layers3Icon />
              )}
              {loading ? t('dubReview.takesLoading') : t('dubReview.takes')}
            </Button>
          </>
        )}
        {reasons.map((reason) => (
          <span
            key={reason}
            className="inline-flex items-center rounded-full bg-warning/10 px-1.5 py-0.5 text-[10px] font-medium text-warning"
          >
            {t(`dubReview.reason.${reason}`)}
          </span>
        ))}
        {segment.seed !== undefined && stage === 'dub' && (
          <span className="text-[10px] text-muted-foreground">{t('dubReview.takePicked')}</span>
        )}
        <Button
          size="xs"
          variant={reviewed ? 'secondary' : 'ghost'}
          className={cn('ml-auto', reviewed && 'text-primary')}
          aria-pressed={reviewed}
          disabled={disabled}
          onClick={() => onReviewed(!reviewed)}
        >
          {reviewed ? <CheckCircle2Icon /> : <CircleIcon />}
          {t('dubReview.reviewed')}
        </Button>
      </div>
      {error && (
        <p role="alert" className="px-1 text-xs text-destructive">
          {error}
        </p>
      )}
      {takes && (
        <div
          role="group"
          aria-label={t('dubReview.takes')}
          className="rounded-lg border border-border/50 bg-muted/15 p-2"
        >
          <div className="mb-1 flex items-center gap-2 text-xs text-muted-foreground">
            <span className="mr-auto">{t('dubReview.takesHint')}</span>
            <Button
              size="icon-xs"
              variant="ghost"
              aria-label={t('common.close')}
              onClick={() => setTakes(null)}
            >
              <XIcon />
            </Button>
          </div>
          <ol className="space-y-1">
            {takes.map((take, index) => (
              <li key={take.seed} className="flex min-w-0 items-center gap-2">
                <span className="w-14 shrink-0 text-xs tabular-nums text-muted-foreground">
                  {t('dubReview.takeLabel', { number: index + 1 })}
                </span>
                <audio
                  controls
                  preload="none"
                  src={apiPath(take.url)}
                  className="h-8 min-w-0 flex-1"
                />
                <Button
                  size="xs"
                  variant="secondary"
                  disabled={disabled}
                  onClick={() => {
                    onUseTake(take);
                    setTakes(null);
                  }}
                >
                  {t('dubReview.useTake')}
                </Button>
              </li>
            ))}
          </ol>
        </div>
      )}
    </div>
  );
}
