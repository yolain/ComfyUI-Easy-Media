import { useState } from 'react'
import { AlertCircle, Cpu, Download, ExternalLink, FolderCog, FolderOpen, LoaderCircle, MemoryStick, Play, Square } from 'lucide-react'
import { Skeleton } from '@/components/ui/skeleton'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { TelaFolderPicker } from '@/components/widgets/TelaFolderPicker'
import { useTelaEngine } from '@/hooks/use-tela-engine'
import type { ReactWidgetProps } from '@/lib/create-react-widget'
import { LocaleContext, useT } from '@/lib/i18n'

const actionClass = 'h-7 w-full min-w-0 gap-1 px-1 [&_svg]:size-3.5'
const pendingColor = 'bg-status-pending/10 text-status-pending'
const stateColors = {
  ready: 'bg-status-ready/10 text-status-ready',
  busy: 'bg-status-active/10 text-status-active',
  starting: pendingColor,
  stopped: 'bg-muted text-muted-foreground',
  unavailable: 'bg-destructive/10 text-destructive',
  missing: 'bg-muted text-muted-foreground',
}
const weights = ['diffusion_model', 'text_encoder', 'video_vae', 'audio_vae']

function EnginePanel({ app, node }: ReactWidgetProps<string>) {
  const t = useT()
  const { status, operation, error, run, cancelInstall } = useTelaEngine(app)
  const [open, setOpen] = useState(false)
  const [pathOpen, setPathOpen] = useState(false)
  const [executable, setExecutable] = useState('')
  const [browsing, setBrowsing] = useState(false)
  const [directoryDraft, setDirectoryDraft] = useState<string>()
  const installDir = directoryDraft ?? status?.install_dir ?? ''
  const [cuda, setCuda] = useState('cu128')
  const [mirror, setMirror] = useState('github')
  const filename = status?.release_files?.[cuda]
  const releasePage = 'https://github.com/sfumato-ai/tela/releases/latest'
  const running = Boolean(status?.pid)
  const ready = status?.state === 'ready'
  const locked = !status || Boolean(operation)
  const version = status?.version ?? status?.installed_version
  if (!status && !error) {
    return (
      <div className="flex h-full flex-col justify-center gap-2 rounded-lg border border-border bg-card px-4 py-3">
        <span className="text-xs font-semibold text-card-foreground">Tela</span>
        <Skeleton className="h-4 w-1/2" />
        <Skeleton className="h-7 w-full" />
      </div>
    )
  }
  const state = !status ? 'unavailable' : !status.installed && !running ? 'missing' : status.state
  const label = t(`tela.${operation ? operation + 'Pending' : state}`)
  const color = operation ? pendingColor : stateColors[state]
  const installLabel = t(status?.installed ? 'tela.update' : 'tela.download')
  function start() {
    const widgets: { name: string, value: unknown }[] = node.widgets ?? []
    const components = Object.fromEntries(widgets.filter(w => weights.includes(w.name)).map(w => [w.name, w.value]))
    void run('start', { components })
  }

  return (
    <div className="flex h-full flex-col justify-center gap-2 rounded-lg border border-border bg-card px-4 py-3 text-xs text-card-foreground">
      <div className="flex items-center gap-2">
        {operation ? <LoaderCircle className="size-4 shrink-0 animate-spin" /> : <Cpu className="size-4 shrink-0 text-primary" />}
        <span className="font-semibold">Tela</span>
        {version && <span className="truncate text-muted-foreground">{version}</span>}
        <Popover open={pathOpen} onOpenChange={next => {
          if (next) setExecutable(status?.executable ?? '')
          setPathOpen(next)
        }}>
          <PopoverTrigger asChild>
            <Button size="icon" variant="ghost" className="size-6 shrink-0 text-muted-foreground"
              disabled={locked} aria-label={t('tela.path')} title={t('tela.path')}>
              <FolderCog />
            </Button>
          </PopoverTrigger>
          <PopoverContent align="start" className="grid w-80 gap-3 p-4 text-xs">
            <span className="font-medium">{t('tela.path')}</span>
            <Input aria-label={t('tela.path')} value={executable} placeholder={t('tela.pathHint')}
              autoComplete="off" spellCheck={false} disabled={running || locked}
              onChange={event => setExecutable(event.target.value)} />
            {running ? <span className="text-muted-foreground">{t('tela.stopToEdit')}</span> : (
              <Button size="sm" disabled={locked || !executable.trim()} onClick={async () => {
                if (await run('configure', { executable: executable.trim() })) setPathOpen(false)
              }}>{t('common.save')}</Button>
            )}
            {error && <span className="break-words text-destructive">{error}</span>}
          </PopoverContent>
        </Popover>
        <Badge variant="outline" className={`ml-auto shrink-0 border-current/20 text-[11px] ${color}`} role="status">
          {label}{operation === 'install' && status?.operation === 'install' ? ` ${status.percent}%` : ''}
        </Badge>
      </div>
      {error ? (
        <Popover>
          <PopoverTrigger asChild>
            <Button variant="ghost" className="h-4 justify-start gap-1 p-0 text-xs text-destructive">
              <AlertCircle /><span className="truncate" role="alert">{error}</span>
            </Button>
          </PopoverTrigger>
          <PopoverContent className="max-h-60 overflow-auto whitespace-pre-wrap break-words p-3 text-xs">{error}</PopoverContent>
        </Popover>
      ) : (
        <div className="flex h-4 items-center justify-between text-[11px] tabular-nums text-muted-foreground">
          <span>{running ? `PID ${status?.pid}` : t('tela.local')}</span>
          {typeof status?.free === 'number' && typeof status.total === 'number' && status.total > 0 &&
            <span>{t('tela.freeMemory')} {(status.free / 1024).toFixed(1)} / {(status.total / 1024).toFixed(1)} GB</span>}
        </div>
      )}
      <div className="grid grid-cols-3 gap-1.5">
        <Button size="sm" variant={running ? 'secondary' : 'default'} className={actionClass}
          disabled={locked || (running ? !ready : !status?.installed)}
          onClick={() => running ? void run('stop') : start()}>
          {running ? <Square /> : <Play />}{t(running ? 'tela.stop' : 'tela.start')}
        </Button>
        <Button size="sm" variant="outline" className={actionClass} disabled={locked || !ready}
          onClick={() => void run('free')}><MemoryStick />{t('tela.free')}</Button>
        {operation === 'install' || operation === 'cancel' ? (
          <Button size="sm" variant="outline" className={actionClass}
            disabled={operation === 'cancel' || !status?.install_id}
            title={t('tela.cancelHint')} onClick={() => void cancelInstall()}>
            <Square />{t('tela.cancelDownload')}
          </Button>
        ) : (
          <Popover open={open} onOpenChange={next => {
            setOpen(next)
            if (!next) setBrowsing(false)
          }}>
            <PopoverTrigger asChild>
              <Button size="sm" variant="outline" className={actionClass} disabled={locked || running}>
                <Download />{installLabel}
              </Button>
            </PopoverTrigger>
            <PopoverContent align="end" className="grid w-80 gap-3 p-4 text-xs">
              {browsing ? (
                <TelaFolderPicker app={app} initialPath={installDir.trim()} onClose={path => {
                  if (path) setDirectoryDraft(path)
                  setBrowsing(false)
                }} />
              ) : (
                <>
                  <div className="flex items-center justify-between gap-1">
                    <span className="font-medium">{t('tela.latest')}</span>
                    <Button asChild variant="link" size="sm" className="h-6 shrink-0 gap-1 p-0 text-xs">
                      <a href={filename ? `${releasePage}/download/${encodeURIComponent(filename)}` : releasePage}
                        target="_blank" rel="noopener noreferrer" title={filename ?? 'GitHub'}>
                        {t('tela.manualDownload')}<ExternalLink className="size-3" />
                      </a>
                    </Button>
                  </div>
                  <div className="grid gap-1.5">
                    <span className="text-muted-foreground">{t('tela.installDir')}</span>
                    <div className="flex items-center gap-1.5">
                      <Input aria-label={t('tela.installDir')} value={installDir} required
                        placeholder={t('tela.installDirHint')} disabled={locked || running}
                        autoComplete="off" spellCheck={false}
                        onChange={event => setDirectoryDraft(event.target.value)} />
                      <Button size="icon" variant="outline" className="shrink-0" disabled={locked || running}
                        title={t('tela.browse')} aria-label={t('tela.browse')} onClick={() => setBrowsing(true)}>
                        <FolderOpen />
                      </Button>
                    </div>
                  </div>
                  <Select value={cuda} onValueChange={setCuda}>
                    <SelectTrigger aria-label="CUDA"><SelectValue /></SelectTrigger>
                    <SelectContent>
                      <SelectItem value="cu128">CUDA 12.8</SelectItem>
                      <SelectItem value="cu134">CUDA 13.4</SelectItem>
                    </SelectContent>
                  </Select>
                  <Select value={mirror} onValueChange={setMirror}>
                    <SelectTrigger aria-label={t('tela.source')}><SelectValue /></SelectTrigger>
                    <SelectContent>
                      <SelectItem value="github">GitHub</SelectItem>
                      <SelectItem value="gh-proxy">{t('tela.cnMirror')}</SelectItem>
                    </SelectContent>
                  </Select>
                  <Button size="sm" disabled={locked || running || !installDir.trim()} onClick={async () => {
                    setOpen(false)
                    if (await run('install', { cuda, mirror, install_dir: installDir.trim() })) setDirectoryDraft(undefined)
                  }}>{installLabel}</Button>
                </>
              )}
            </PopoverContent>
          </Popover>
        )}
      </div>
    </div>
  )
}

export function TelaEngineWidget(props: ReactWidgetProps<string>) {
  return (
    <LocaleContext.Provider value={props.app.ui?.settings?.settingsValues?.['Comfy.Locale']}>
      <EnginePanel {...props} />
    </LocaleContext.Provider>
  )
}
