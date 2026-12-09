import { useQuery } from '@tanstack/react-query'
import { Link } from 'react-router-dom'
import { checkHealth } from '../../api/client'
import { providerLabel } from '../../theme'

const TODAY = new Date().toLocaleDateString(undefined, {
  weekday: 'long',
  day: 'numeric',
  month: 'long',
  year: 'numeric',
})

/** Newspaper-style top strip: wordmark, date, and whether AI assessments are on. */
export function Masthead() {
  return (
    <header className="px-4 sm:px-8 pt-5">
      <div className="mx-auto max-w-6xl">
        <div className="flex items-center justify-between gap-4 pb-3">
          <Link to="/" className="font-display text-xl leading-none hover:text-accent transition-colors">
            Candidate Recommender
          </Link>
          <span className="label hidden md:block">{TODAY}</span>
          <ServiceStatus />
        </div>
        {/* Broadsheet double rule */}
        <div className="border-t-[3px] border-ink" />
        <div className="mt-[3px] border-t border-ink" />
      </div>
    </header>
  )
}

function ServiceStatus() {
  const health = useQuery({
    queryKey: ['health'],
    queryFn: checkHealth,
    refetchInterval: 30_000,
    retry: false,
  })

  let dot = 'var(--ink-3)'
  let text = 'Checking services…'
  let title = ''
  if (health.isError) {
    dot = 'var(--cat-not)'
    text = 'API offline'
    title = 'Start the app with `make start`.'
  } else if (health.data?.llm_available) {
    const { llm_provider: provider, llm_model: model } = health.data
    dot = 'var(--cat-perfect)'
    if (provider === 'ollama' || provider === 'local') {
      text = `AI on · ${model}`
      title = 'Each candidate gets a written assessment from the model on this machine.'
    } else {
      text = `AI on · ${providerLabel(provider)}`
      title = `Assessments by ${model} on ${providerLabel(provider)}. Resume text, with personal details removed, is sent to ${providerLabel(provider)}.`
    }
  } else if (health.data) {
    const { llm_provider: provider, llm_model: model } = health.data
    dot = 'var(--cat-good)'
    text = 'Template summaries'
    title =
      provider === 'ollama'
        ? `Ollama or ${model} isn't available, so summaries come from a template.`
        : provider === 'local'
        ? `The local model server or ${model} isn't available, so summaries come from a template.`
        : `${providerLabel(provider)} isn't reachable (check the API key), so summaries come from a template.`
  }

  return (
    <span className="label flex items-center gap-2 text-ink-2 whitespace-nowrap" title={title} role="status">
      <span className="relative flex h-2 w-2">
        {health.data?.llm_available && (
          <span className="absolute inline-flex h-full w-full rounded-full opacity-60 animate-ping" style={{ background: dot }} />
        )}
        <span className="relative inline-flex h-2 w-2 rounded-full" style={{ background: dot }} />
      </span>
      {text}
    </span>
  )
}
