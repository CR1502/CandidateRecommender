import { readFile } from 'node:fs/promises'
import { expect, test, type Page } from '@playwright/test'
import type { Candidate, RankResponse } from '../src/types'

const jobDescription = 'We need a backend engineer with experience building Python services.'
const candidate: Candidate = {
  rank: 1,
  candidate_name: 'Sample Engineer',
  filename: 'candidate.txt',
  percentage_score: 80,
  composite_score: 0.8,
  similarity_score: 0.8,
  semantic_score: 0.8,
  skill_coverage_score: 0.8,
  experience_score: null,
  category: 'Ideal Candidate',
  category_emoji: '',
  category_color: '',
  matching_skills: ['Python'],
  fit_summary: '',
  strengths: [],
  gaps: [],
  evidence: [],
  recommendation: null,
  summary_source: 'pending',
  summary_model: null,
  contact: {},
}
const ranked: RankResponse = {
  candidates: [candidate],
  total_processed: 1,
  total_duration_ms: 100,
  job_description: jobDescription,
  skipped_files: [],
}

type Harness = Window & {
  sendRankingEvent: (chunk: string) => void
  rankingAborted: boolean
  rankingForm: { description: FormDataEntryValue | null; filenames: string[]; topK: boolean }
}

async function openShortlist(page: Page, initial: RankResponse = ranked) {
  await page.route('**/api/health', route => route.fulfill({ json: {
    status: 'ok', llm_available: true, llm_provider: 'ollama', llm_model: 'test-model',
  } }))
  await page.addInitScript(({ initial, heartbeat }) => {
    const harness = window as unknown as Harness
    const browserFetch = window.fetch.bind(window)
    window.fetch = (input, options) => {
      if (input !== '/api/rank/stream') return browserFetch(input, options)
      const form = options?.body as FormData
      harness.rankingForm = {
        description: form.get('job_description'),
        filenames: form.getAll('files').map(file => (file as File).name),
        topK: form.has('top_k'),
      }
      const stream = new ReadableStream<Uint8Array>({
        start(controller) {
          const encoder = new TextEncoder()
          harness.sendRankingEvent = chunk => controller.enqueue(encoder.encode(chunk))
          harness.sendRankingEvent(initial + heartbeat)
          options?.signal?.addEventListener('abort', () => {
            harness.rankingAborted = true
            controller.error(new DOMException('Aborted', 'AbortError'))
          }, { once: true })
        },
      })
      return Promise.resolve(new Response(stream, { headers: { 'Content-Type': 'text/event-stream' } }))
    }
  }, { initial: event('ranked', initial), heartbeat: ': keep-alive\n\n' })

  await page.goto('/')
  await page.getByLabel('Job description').fill(jobDescription)
  await page.locator('input[type=file]').setInputFiles({
    name: 'candidate.txt', mimeType: 'text/plain', buffer: Buffer.from('Sample Engineer, Python developer'),
  })
  await page.getByRole('button', { name: 'Rank candidates' }).click()
  await expect(page).toHaveURL(/\/results$/)
  await expect(page.getByText(initial.candidates[0].candidate_name)).toBeVisible()
  await expect(page.getByText('Writing assessments')).toBeVisible()
  expect(await page.evaluate(() => (window as unknown as Harness).rankingForm)).toEqual({
    description: jobDescription, filenames: ['candidate.txt'], topK: false,
  })
}

function event(name: string, data: unknown) {
  return `event: ${name}\ndata: ${JSON.stringify(data)}\n\n`
}

async function exportCsv(page: Page, button: string) {
  const pending = page.waitForEvent('download')
  await page.getByRole('button', { name: button, exact: true }).click()
  const download = await pending
  return { filename: download.suggestedFilename(), text: await readFile(await download.path(), 'utf8') }
}

test('shows scores before notes, applies streamed evidence, and exports finished assessments', async ({ page }) => {
  await openShortlist(page)
  const assessed: Candidate = {
    ...candidate,
    fit_summary: 'The candidate built Python services.',
    evidence: ['Resume — Built Python services in production'],
    recommendation: 'Yes',
    summary_source: 'llm',
    summary_model: 'ollama/test-model',
  }
  await page.evaluate(update => {
    const harness = window as unknown as Harness
    harness.sendRankingEvent(update.slice(0, 20))
    harness.sendRankingEvent(update.slice(20))
  }, event('assessment', assessed))

  await page.getByRole('button', { name: /Sample Engineer/ }).click()
  await expect(page.getByText(assessed.fit_summary)).toBeVisible()
  await page.getByText('Source excerpts').click()
  await expect(page.getByText(assessed.evidence[0])).toBeVisible()
  await page.evaluate(result => (window as unknown as Harness).sendRankingEvent(result),
    event('result', { ...ranked, candidates: [assessed] }))
  await expect(page.getByText('Writing assessments')).toHaveCount(0)
  const csv = await exportCsv(page, 'Export CSV')
  expect(csv.filename).toBe('candidates.csv')
  expect(csv.text).toContain(',AI,Yes,')
})

test('stops the request and marks unassessed rows in the partial CSV', async ({ page }) => {
  await openShortlist(page)
  await page.getByRole('button', { name: 'Stop', exact: true }).click()
  await expect(page.getByText('Not assessed', { exact: true })).toBeVisible()
  expect(await page.evaluate(() => (window as unknown as Harness).rankingAborted)).toBe(true)
  const csv = await exportCsv(page, 'Export partial CSV')
  expect(csv.filename).toBe('candidates-partial.csv')
  expect(csv.text).toContain(',Not assessed,')
})

test('lists skipped files and keeps candidate text from running as spreadsheet formulas', async ({ page }) => {
  const hostile: Candidate = {
    ...candidate,
    candidate_name: '=HYPERLINK("http://example.test","Open")',
    matching_skills: ['@SUM(A1)', 'Python'],
    contact: { phone: '+1 555 0100' },
  }
  await openShortlist(page, {
    ...ranked,
    candidates: [hostile],
    skipped_files: [{ filename: 'divider.txt', reason: 'No readable words, only symbols or divider lines.' }],
  })
  await page.getByText('1 file was not ranked').click()
  await expect(page.getByText('No readable words, only symbols or divider lines.')).toBeVisible()

  const csv = await exportCsv(page, 'Export partial CSV')
  const row = csv.text.split('\n')[1]
  expect(row).toContain(`"'=HYPERLINK(""http://example.test"",""Open"")"`)
  expect(row).toContain(`'@SUM(A1); Python`)
  expect(row).toContain(`'+1 555 0100`)
  expect(row).toMatch(/^1,/)  // numbers are left alone
})
