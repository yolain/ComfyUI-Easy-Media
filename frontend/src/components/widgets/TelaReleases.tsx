import { useState } from 'react'
import type { ComfyApp } from '@comfyorg/comfyui-frontend-types'
import { Download, ExternalLink, LoaderCircle, RefreshCw } from 'lucide-react'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { useTelaReleases } from '@/hooks/use-tela-releases'
import { useT } from '@/lib/i18n'

interface Props {
  app: ComfyApp
  source: string
  disabled: boolean
  install: (tag: string, filename: string) => void
}

export function TelaReleases({ app, source, disabled, install }: Props) {
  const t = useT()
  const { catalog, error, loading, retry } = useTelaReleases(app, source)
  const [tag, setTag] = useState('')
  const [filename, setFilename] = useState('')
  const release = catalog?.releases.find(row => row.tag === tag) ?? catalog?.releases[0]
  const selected = release?.packages.find(pkg => pkg.name === (filename || release.recommended)) ?? release?.packages[0]
  const repo = source === 'slim' ? 'yolain/tela-slim-ci' : 'sfumato-ai/tela'
  return <>
    <div className="flex items-center justify-between gap-2 text-muted-foreground">
      <Button asChild variant="link" size="sm" className="h-6 p-0 text-xs">
        <a href={`https://github.com/${repo}/releases`} target="_blank" rel="noopener noreferrer">{repo}<ExternalLink /></a>
      </Button>
      {catalog?.sm && <span>{catalog.sm} · CUDA {catalog.driver}</span>}
      <Button variant="ghost" size="icon" className="size-6" aria-label={t('tela.refresh')} disabled={loading} onClick={retry}>
        {loading ? <LoaderCircle className="animate-spin" /> : <RefreshCw />}
      </Button>
    </div>
    {error && <span role="alert" className="break-words text-destructive">{error}</span>}
    {catalog?.stale && <span className="text-muted-foreground">{t('tela.cached')}</span>}
    {catalog && !release && <span>{t('tela.noReleases')}</span>}
    {release && selected && <>
      <div className="grid max-h-48 gap-1 overflow-y-auto rounded-md border border-border p-1">
        {catalog?.releases.map(row => (
          <Button key={row.tag} variant={release.tag === row.tag ? 'secondary' : 'ghost'}
            className="h-9 justify-start gap-2 text-xs" aria-pressed={release.tag === row.tag}
            onClick={() => { setTag(row.tag); setFilename('') }}>
            <span className="font-mono">{row.tag}</span>
            <Badge variant="outline" className={row.stable ? 'text-status-ready' : 'text-muted-foreground'}>
              {t(row.stable ? 'tela.stable' : 'tela.snapshot')}
            </Badge>
            <span className="ml-auto text-muted-foreground">{row.date}</span>
          </Button>
        ))}
      </div>
      <div className="flex items-center gap-2">
        <Select value={selected.name} onValueChange={setFilename}>
          <SelectTrigger className="min-w-0 flex-1 text-xs [&>span]:truncate" aria-label={t('tela.package')}><SelectValue /></SelectTrigger>
          <SelectContent>{release.packages.map(pkg => (
            <SelectItem key={pkg.name} value={pkg.name} className="text-xs">
              {pkg.name} · {(pkg.size / 1e6).toFixed(1)} MB
            </SelectItem>
          ))}</SelectContent>
        </Select>
        <Button asChild variant="outline" size="sm">
          <a href={selected.url} target="_blank" rel="noopener noreferrer">{t('tela.manualDownload')}<ExternalLink /></a>
        </Button>
      </div>
      {!release.recommended && <span className="text-muted-foreground">{t('tela.noMatch')}</span>}
      {release.recommended && selected.name !== release.recommended &&
        <Button variant="link" size="sm" onClick={() => setFilename('')}>{t('tela.useMatch')}</Button>}
      <Button disabled={disabled || !release.recommended || selected.name !== release.recommended}
        onClick={() => install(release.tag, release.recommended)}>
        <Download />{t('tela.autoInstall')}
      </Button>
    </>}
  </>
}
