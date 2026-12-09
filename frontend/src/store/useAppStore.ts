import { create } from 'zustand'
import { createJSONStorage, persist } from 'zustand/middleware'
import { getErrorMessage, rankCandidates } from '../api/client'
import type { AssessmentUpdate, Candidate, RankProgress, RankResponse, SkippedFile } from '../types'

/**
 * A ranking run. It lives here rather than in a page because it outlives the
 * Home page: the results page opens as soon as the ranking arrives, and
 * assessments keep streaming into it.
 *
 * idle → ranking (reading + scoring) → assessing (results shown, notes
 * arriving) → done | error | cancelled
 */
export type RunStatus = 'idle' | 'ranking' | 'assessing' | 'done' | 'error' | 'cancelled'

interface Run {
  status: RunStatus
  progress: RankProgress | null
  error: string | null
}

interface AppStore {
  jobDescription: string
  files: File[]
  candidates: Candidate[]
  /** Uploads that weren't ranked, each with the reason. */
  skippedFiles: SkippedFile[]
  totalProcessed: number
  totalDurationMs: number
  jobDescriptionSnapshot: string
  showNotRecommended: boolean
  categoryFilter: string | null
  searchQuery: string
  run: Run

  setJobDescription: (v: string) => void
  setFiles: (v: File[]) => void
  setResults: (data: RankResponse) => void
  applyAssessment: (update: AssessmentUpdate) => void
  /** Start ranking the current form. `onRanked` fires once scores are in. */
  startRanking: (onRanked?: () => void) => Promise<void>
  cancelRanking: () => void
  setShowNotRecommended: (v: boolean) => void
  setCategoryFilter: (v: string | null) => void
  setSearchQuery: (v: string) => void
  reset: () => void
}

const idleRun: Run = { status: 'idle', progress: null, error: null }

const initial = {
  jobDescription: '',
  files: [] as File[],
  candidates: [] as Candidate[],
  skippedFiles: [] as SkippedFile[],
  totalProcessed: 0,
  totalDurationMs: 0,
  jobDescriptionSnapshot: '',
  showNotRecommended: false,
  categoryFilter: null as string | null,
  searchQuery: '',
  run: idleRun,
}

let controller: AbortController | null = null

export const useAppStore = create<AppStore>()(
  persist(
    (set, get) => ({
      ...initial,
      setJobDescription: (v) => set({ jobDescription: v }),
      setFiles: (v) => set({ files: v }),
      setResults: (data) => set({
        candidates: data.candidates,
        skippedFiles: data.skipped_files,
        totalProcessed: data.total_processed,
        totalDurationMs: data.total_duration_ms,
        jobDescriptionSnapshot: data.job_description,
      }),
      applyAssessment: (update) => set(state => ({
        candidates: state.candidates.map(c => (c.rank === update.rank ? { ...c, ...update } : c)),
      })),

      startRanking: async (onRanked) => {
        controller?.abort()
        const mine = new AbortController()
        controller = mine
        const { jobDescription, files } = get()
        set({ run: { status: 'ranking', progress: null, error: null } })
        // Ignore events from a run that has since been replaced
        const current = () => controller === mine
        try {
          const result = await rankCandidates(
            jobDescription,
            files,
            {
              onProgress: (progress) => current() && set(s => ({ run: { ...s.run, progress } })),
              onRanked: (ranked) => {
                if (!current()) return
                set({ categoryFilter: null, searchQuery: '' })
                get().setResults(ranked)
                set(s => ({ run: { ...s.run, status: 'assessing' } }))
                onRanked?.()
              },
              onAssessment: (update) => current() && get().applyAssessment(update),
            },
            mine.signal,
          )
          if (!current()) return
          get().setResults(result)
          set({ run: { status: 'done', progress: null, error: null } })
        } catch (err) {
          if (!current()) return
          const cancelled = err instanceof Error && err.name === 'AbortError'
          set(s => ({
            run: {
              status: cancelled ? 'cancelled' : 'error',
              progress: s.run.progress,
              error: cancelled ? null : getErrorMessage(err),
            },
          }))
        } finally {
          if (current()) controller = null
        }
      },
      cancelRanking: () => controller?.abort(),

      setShowNotRecommended: (v) => set({ showNotRecommended: v }),
      setCategoryFilter: (v) => set({ categoryFilter: v }),
      setSearchQuery: (v) => set({ searchQuery: v }),
      reset: () => set(initial),
    }),
    {
      // Results survive a page refresh but not closing the tab (they include
      // candidates' contact details). File objects can't be serialised, and a
      // run can't survive a reload: its pending cards show "not assessed".
      name: 'candidate-recommender',
      storage: createJSONStorage(() => sessionStorage),
      // eslint-disable-next-line @typescript-eslint/no-unused-vars
      partialize: ({ files, run, ...rest }) => rest,
    },
  ),
)

/** True while assessments are still being written for the shown results. */
export const useAssessing = () => useAppStore(s => s.run.status === 'assessing')
