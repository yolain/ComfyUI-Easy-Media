import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { ReactWidgetProps } from '@/lib/create-react-widget'
import { TelaEngineWidget } from '@/components/widgets/TelaEngineWidget'

const components = { diffusion_model: 'h3.safetensors', text_encoder: 'auto', video_vae: 'v', audio_vae: 'a' }
const stopped = { installed: true, state: 'stopped', operation: '' }
const ready = { ...stopped, state: 'ready', pid: 42, version: '0.5.26', free: 8192, total: 24576 }

const filename = 'tela-linux-x86_64-cu128.tar.gz'
const selection = { source: 'upstream', tag: 'v0.6.3', filename }
const catalog = { sm: 'sm89', driver: '12.8', releases: [{
  tag: selection.tag, stable: true, recommended: filename,
  packages: [{ name: filename, size: 1000000, url: `https://github.com/sfumato-ai/tela/releases/download/v0.6.3/${filename}` }],
}] }

const slimName = 'tela-slim-20261231-122241-cu134-sm89.tar.xz'
const slimCatalog = { ...catalog, releases: [
  { tag: '2026-12-31', stable: false, recommended: '',
    packages: [{ name: slimName, size: 55000000, url: `https://github.com/yolain/tela-slim-ci/releases/download/2026-12-31/${slimName}` }] },
  { tag: 'v0.6.4', stable: true, recommended: '', packages: catalog.releases[0].packages },
] }

beforeEach(() => sessionStorage.clear())

function mount(initial: object, locale = 'en', confirm = vi.fn(), releases = vi.fn()) {
  const fetchApi = vi.fn().mockResolvedValueOnce(Response.json(initial))
  const props = {
    app: { api: { fetchApi: (url: string, init: RequestInit) => {
      const body = init.body && JSON.parse(String(init.body))
      if (body?.action === 'releases') return releases(body) ?? Promise.resolve(Response.json(body.source === 'slim' ? slimCatalog : catalog))
      return fetchApi(url, init)
    } }, extensionManager: { dialog: { confirm } }, ui: { settings: { settingsValues: { 'Comfy.Locale': locale } } } },
    node: { widgets: Object.entries({ ...components, engine: 'local', spectral: 'off' }).map(([name, value]) => ({ name, value })) },
  } as unknown as ReactWidgetProps<string>
  render(<TelaEngineWidget {...props} />)
  return fetchApi
}

describe('TelaEngineWidget', () => {
  it('shows a disabled auto-start control while stopped', async () => {
    const api = mount(stopped)
    expect(screen.queryByRole('status')).toBeNull()
    expect(screen.queryByText('Install')).toBeNull()
    expect((await screen.findByText('Stopped')).classList.contains('text-muted-foreground')).toBe(true)
    expect(screen.getByRole('button', { name: 'Auto start' }).hasAttribute('disabled')).toBe(true)
    expect(api).toHaveBeenCalledTimes(1)
  })

  it('frees VRAM and stops the running local process', async () => {
    const api = mount(ready)
    expect((await screen.findByText('Ready')).classList.contains('text-status-ready')).toBe(true)
    expect(await screen.findByText('PID 42')).toBeTruthy()
    expect(screen.getByText('Free VRAM 8.0 / 24.0 GB')).toBeTruthy()
    api.mockResolvedValueOnce(Response.json(ready))
    fireEvent.click(screen.getByText('Free VRAM'))
    await waitFor(() => expect(screen.getByText('Ready')).toBeTruthy())
    expect(JSON.parse(api.mock.calls[1][1].body)).toEqual({ action: 'free' })
    api.mockResolvedValueOnce(Response.json(stopped))
    fireEvent.click(screen.getByText('Stop'))
    expect(await screen.findByText('Stopped')).toBeTruthy()
    expect(JSON.parse(api.mock.calls[2][1].body)).toEqual({ action: 'stop' })
    expect(screen.getByRole('button', { name: 'Auto start' }).hasAttribute('disabled')).toBe(true)
  })

  it('shows the installed version before starting the engine', async () => {
    mount({ ...stopped, installed_version: '0.5.26' })
    await screen.findByText('Stopped')
    expect(screen.getByText('0.5.26')).toBeTruthy()
  })

  it('disables maintenance for active jobs', async () => {
    mount({ ...ready, state: 'busy' }, 'zh')
    expect((await screen.findByText('运行中')).classList.contains('text-status-active')).toBe(true)
    for (const name of ['停止', '清理显存', '更新']) {
      expect(screen.getByRole('button', { name }).hasAttribute('disabled')).toBe(true)
    }
  })

  it('requires an explicit install click and reports an installation failure', async () => {
    const api = mount({ ...stopped, installed: false })
    await screen.findByText('Not configured')
    fireEvent.click(screen.getByText('Install'))
    fireEvent.click(await screen.findByText('Upstream'))
    expect(await screen.findByText('Download and install automatically')).toBeTruthy()
    expect(api).toHaveBeenCalledTimes(1)
    const directory = screen.getByRole('textbox', { name: 'Install directory on the ComfyUI host' })
    expect(directory.getAttribute('value')).toBe('')
    expect(screen.getByText('Download and install automatically').hasAttribute('disabled')).toBe(true)
    fireEvent.change(directory, { target: { value: '  D:\\AI Tools\\Tela  ' } })
    api.mockResolvedValueOnce(Response.json({ error: 'Checksum failed' }, { status: 400 }))
      .mockResolvedValueOnce(Response.json({ ...stopped, installed: false }))
    fireEvent.click(screen.getByText('Download and install automatically'))
    expect((await screen.findByRole('alert')).textContent).toContain('Checksum failed')
    expect(JSON.parse(api.mock.calls[1][1].body)).toEqual({ action: 'install', ...selection, mirror: 'github', install_dir: 'D:\\AI Tools\\Tela' })
  })
})

it('only saves the host executable after confirmation', async () => {
  const api = mount({ ...stopped, installed: false })
  await screen.findByText('Not configured')
  fireEvent.click(screen.getByRole('button', { name: 'Executable path' }))
  const input = await screen.findByRole('textbox', { name: 'Executable path' })
  fireEvent.change(input, { target: { value: ' /opt/tela/bin/tela ' } })
  expect(api).toHaveBeenCalledTimes(1)
  api.mockResolvedValueOnce(Response.json({ ...stopped, executable: '/opt/tela/bin/tela' }))
  fireEvent.click(screen.getByText('Save'))
  await screen.findByText('Stopped')
  expect(JSON.parse(api.mock.calls[1][1].body)).toEqual({ action: 'configure', executable: '/opt/tela/bin/tela' })
  expect(screen.getByRole('button', { name: 'Auto start' }).hasAttribute('disabled')).toBe(true)
})

it('cancels the current download while the install request is still pending', async () => {
  const api = mount({ ...stopped, install_dir: '/mnt/tela' })
  fireEvent.click(await screen.findByText('Update'))
  fireEvent.click(await screen.findByText('Upstream'))
  await screen.findByText('Download and install automatically')
  let finish!: (response: Response) => void
  const install = new Promise<Response>(resolve => { finish = resolve })
  const active = { ...stopped, operation: 'install', percent: 33, install_id: 'current' }
  api.mockReturnValueOnce(install)
    .mockRejectedValueOnce(new TypeError('fetch failed'))
    .mockResolvedValueOnce(Response.json(active))
    .mockResolvedValueOnce(Response.json({ ...active, operation: 'cancel' }))
    .mockResolvedValueOnce(Response.json(stopped))
  fireEvent.click(screen.getByText('Download and install automatically'))
  await waitFor(() => expect(api).toHaveBeenCalledTimes(3))
  expect(screen.queryByRole('alert')).toBeNull()
  await screen.findByText('Installing 33%', {}, { timeout: 2500 })
  fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
  await screen.findByText('Cancelling')
  expect(JSON.parse(api.mock.calls[4][1].body)).toEqual({ action: 'cancel', install_id: 'current' })
  expect(screen.getByRole('button', { name: 'Cancel' }).hasAttribute('disabled')).toBe(true)
  finish(Response.json(stopped))
  await screen.findByText('Stopped')
  expect(screen.getByText('Update')).toBeTruthy()
})

it.each([false, true])('uses Comfy confirmation before reinstalling (accept=%s)', async accept => {
  const confirm = vi.fn().mockResolvedValue(accept)
  const api = mount({ ...stopped, install_dir: '/mnt/old' }, 'zh', confirm)
  const confirmation = { current: accept ? '0.5.27' : '0.5.26', latest: 'v0.5.26', downgrade: accept }
  fireEvent.click(await screen.findByText('更新'))
  fireEvent.click(await screen.findByText('上游完整版'))
  await screen.findByText('自动下载并安装')
  const directory = screen.getByRole('textbox', { name: '下载及安装目录（ComfyUI 主机）' })
  expect(directory.getAttribute('value')).toBe('/mnt/old')
  fireEvent.change(directory, { target: { value: '/mnt/new' } })
  api.mockResolvedValueOnce(Response.json({ ...stopped, confirmation }))
  if (accept) api.mockResolvedValueOnce(Response.json(stopped))
  api.mockResolvedValueOnce(Response.json(stopped))
  fireEvent.click(screen.getByText('自动下载并安装'))
  await waitFor(() => expect(confirm).toHaveBeenCalledWith({
    title: 'Tela 更新', message: expect.stringContaining(accept ? '降级到 v0.5.26' : '当前版本为'),
  }))
  await screen.findByText('已停止')
  const posts = api.mock.calls.filter(([, init]) => init.method === 'POST')
  expect(posts).toHaveLength(accept ? 2 : 1)
  if (accept) expect(JSON.parse(posts[1][1].body)).toEqual({ action: 'install', ...selection, mirror: 'github', install_dir: '/mnt/new', confirmation })
})

it('browses host drives and folders without starting an install until confirmed', async () => {
  const api = mount({ ...stopped, installed: false }, 'zh')
  fireEvent.click(await screen.findByText('下载'))
  const drive = 'D:\\'
  const path = drive + 'AI Tools'
  const root = { path: '', parent: null, folders: [{ name: drive, path: drive }] }
  const listing = { path: drive, parent: '', folders: [{ name: 'AI Tools', path }] }
  const empty = { path, parent: drive, folders: [] }
  for (const response of [root, listing, empty, listing, empty, empty]) {
    api.mockResolvedValueOnce(Response.json(response))
  }
  fireEvent.click(await screen.findByRole('button', { name: '选择文件夹' }))
  fireEvent.click(await screen.findByText(drive))
  fireEvent.click(await screen.findByText('AI Tools'))
  await screen.findByText('没有子文件夹')
  fireEvent.click(screen.getByRole('button', { name: '返回上一级' }))
  fireEvent.click(await screen.findByText('AI Tools'))
  await screen.findByText('没有子文件夹')
  fireEvent.click(screen.getByRole('button', { name: '选择此文件夹' }))
  const input = await screen.findByRole('textbox')
  expect(input.getAttribute('value')).toBe(path)
  fireEvent.click(screen.getByRole('button', { name: '选择文件夹' }))
  await screen.findByText('没有子文件夹')
  fireEvent.click(screen.getByRole('button', { name: '取消' }))
  expect((await screen.findByRole('textbox')).getAttribute('value')).toBe(path)
  expect(api.mock.calls.slice(1).map(([, init]) => JSON.parse(init.body))).toEqual(
    ['', drive, path, drive, path, path].map(path => ({ action: 'browse', path })),
  )
})

it('links directly to the host package without requiring an install directory', async () => {
  const filename = 'tela-linux-x86_64-cu128.tar.gz'
  mount({ ...stopped, release_files: { cu128: filename } })
  fireEvent.click(await screen.findByText('Update'))
  fireEvent.click(await screen.findByText('Upstream'))
  const link = await screen.findByRole('link', { name: 'Manual download' })
  expect(link.getAttribute('href')).toBe(`https://github.com/sfumato-ai/tela/releases/download/v0.6.3/${filename}`)
  expect(link.getAttribute('target')).toBe('_blank')
})

it('distinguishes slim snapshots and stable releases and keeps unmatched packages manual', async () => {
  const api = mount({ ...stopped, install_dir: '/mnt/tela' })
  fireEvent.click(await screen.findByText('Update'))
  await screen.findByRole('dialog')
  await screen.findByText('Snapshot')
  expect(screen.getByText('Stable')).toBeTruthy()
  expect(screen.getByText('Download and install automatically').hasAttribute('disabled')).toBe(true)
  expect(screen.getByRole('link', { name: 'Manual download' }).getAttribute('href'))
    .toBe(slimCatalog.releases[0].packages[0].url)
  fireEvent.click(screen.getByText('v0.6.4'))
  api.mockResolvedValueOnce(Response.json({ path: '/mnt/tela', parent: '/mnt', folders: [] }))
  fireEvent.click(screen.getByRole('button', { name: 'Browse folders' }))
  await screen.findByText('No subfolders')
  fireEvent.click(screen.getByRole('button', { name: 'Select folder' }))
  expect(screen.getByText('v0.6.4').closest('button')?.getAttribute('aria-pressed')).toBe('true')
})

it('clears a timed-out install request when polling finds the download running', async () => {
  const api = mount({ ...stopped, install_dir: '/mnt/tela', executable: '/old/tela' })
  fireEvent.click(await screen.findByText('Update'))
  fireEvent.click(await screen.findByText('Upstream'))
  api.mockRejectedValueOnce(new Error('fetch timeout'))
    .mockResolvedValueOnce(Response.json({ ...stopped, executable: '/old/tela', operation: 'install', percent: 58 }))
  fireEvent.click(await screen.findByText('Download and install automatically'))
  await screen.findByText('Installing 58%')
  expect(screen.queryByRole('alert')).toBeNull()
})

it.each(['Install', 'Update'])('opens Slim CI first every time %s is clicked', async label => {
  mount({ ...stopped, installed: label === 'Update', release_files: { cu128: filename } })
  fireEvent.click(await screen.findByText(label))
  await screen.findByText('Snapshot')
  expect(screen.getByText('Slim CI (unofficial)').getAttribute('aria-pressed')).toBe('true')
  fireEvent.click(screen.getByText('Upstream'))
  await screen.findByText(selection.tag)
  expect(screen.queryByText('Snapshot')).toBeNull()
  fireEvent.click(screen.getByRole('button', { name: 'Close' }))
  fireEvent.click(await screen.findByText(label))
  await screen.findByText('Snapshot')
  expect(screen.getByText('Slim CI (unofficial)').getAttribute('aria-pressed')).toBe('true')
})

it('reuses each source across tabs and dialog opens and keeps the last successful refresh', async () => {
  const releases = vi.fn()
  mount(stopped, 'en', vi.fn(), releases)
  fireEvent.click(await screen.findByText('Update'))
  await screen.findByText('Snapshot')
  fireEvent.click(screen.getByText('Upstream'))
  await screen.findByText(selection.tag)
  fireEvent.click(screen.getByText('Slim CI (unofficial)'))
  expect(screen.getByText('Snapshot')).toBeTruthy()
  expect(releases).toHaveBeenCalledTimes(2)
  const refresh = screen.getByRole('button', { name: 'Refresh releases' })
  releases.mockResolvedValueOnce(Response.json({ ...slimCatalog, releases: [{ ...slimCatalog.releases[0], tag: '2027-01-01' }] }))
  fireEvent.click(refresh)
  await screen.findByText('2027-01-01')
  expect(releases).toHaveBeenLastCalledWith({ action: 'releases', source: 'slim', refresh: true })
  releases.mockRejectedValueOnce(new Error('timeout'))
  fireEvent.click(refresh)
  await screen.findByRole('alert')
  expect(screen.getByText('2027-01-01')).toBeTruthy()
  fireEvent.click(screen.getByRole('button', { name: 'Close' }))
  fireEvent.click(await screen.findByText('Update'))
  expect(await screen.findByText('2027-01-01')).toBeTruthy()
  expect(releases).toHaveBeenCalledTimes(4)
})
