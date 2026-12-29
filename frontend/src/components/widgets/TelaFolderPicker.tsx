import type { ComfyApp } from '@comfyorg/comfyui-frontend-types'
import { ArrowUp, Folder, HardDrive, LoaderCircle } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { useTelaFolders } from '@/hooks/use-tela-folders'
import { useT } from '@/lib/i18n'

interface Props {
  app: ComfyApp
  initialPath: string
  onClose: (path?: string) => void
}

export function TelaFolderPicker({ app, initialPath, onClose }: Props) {
  const t = useT()
  const { path, listing, error, navigate } = useTelaFolders(app, initialPath)
  const current = (listing?.path ?? path) || t('tela.drives')
  const parent = error && path ? '' : listing?.parent
  const Icon = listing?.path ? Folder : HardDrive

  return (
    <>
      <div className="flex min-w-0 items-center gap-2">
        <Button size="icon" variant="outline" className="size-7 shrink-0" disabled={parent == null}
          aria-label={t('tela.up')} title={t('tela.up')} onClick={() => navigate(parent ?? '')}>
          <ArrowUp />
        </Button>
        <span className="truncate font-medium" dir="auto" title={current}>{current}</span>
      </div>
      <div className="h-44 min-w-0 overflow-y-auto overscroll-contain rounded-md border border-border p-1"
        onWheel={event => event.stopPropagation()}>
        {error ? (
          <div role="alert" className="break-words p-2 text-destructive">{t('tela.browseError')} · {error}</div>
        ) : !listing ? (
          <LoaderCircle className="mx-auto mt-16 size-4 animate-spin text-muted-foreground" />
        ) : listing.folders.length === 0 ? (
          <div className="mt-16 text-center text-muted-foreground">{t('tela.emptyFolder')}</div>
        ) : listing.folders.map(folder => (
          <Button key={folder.path} size="sm" variant="ghost" className="w-full justify-start px-2"
            title={folder.path} onClick={() => navigate(folder.path)}>
            <Icon className="text-muted-foreground" />
            <span className="truncate">{folder.name}</span>
          </Button>
        ))}
      </div>
      <div className="flex justify-end gap-2">
        <Button size="sm" variant="outline" onClick={() => onClose()}>{t('common.cancel')}</Button>
        <Button size="sm" disabled={!listing?.path} onClick={() => onClose(listing?.path)}>
          {t('tela.chooseFolder')}
        </Button>
      </div>
    </>
  )
}
