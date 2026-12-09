import type {
  Info, InstRow, ItemPayload, Job, JobKind, JobPreview, JobsOverview, MergeResult, ModelStatus, PollResult, ProjectMeta,
  ProjectPayload, SamResult, SourceInfo, SourceItem, Status, Task, WritebackResult, DiscussCandidate, BrowseResult, ImportInspect,
  SettingsPayload, SettingsValues, UploadInfo, UploadStart, UploadResult,
} from './types'

export class ApiError extends Error {
  status: number
  data: Record<string, unknown> | null
  constructor(status: number, message: string, data: Record<string, unknown> | null) {
    super(message)
    this.status = status
    this.data = data
  }
}

let userName = ''
export const setApiUser = (u: string) => { userName = u.trim() }

async function req<T>(method: string, url: string, body?: unknown, signal?: AbortSignal): Promise<T> {
  const headers: Record<string, string> = {}
  if (userName) headers['X-User'] = encodeURIComponent(userName)
  if (body !== undefined) headers['Content-Type'] = 'application/json'
  let r: Response
  try {
    r = await fetch(url, { method, headers, body: body === undefined ? undefined : JSON.stringify(body), signal })
  } catch (e) {
    if ((e as Error).name === 'AbortError') throw e
    throw new ApiError(0, '서버에 연결할 수 없습니다', null)
  }
  const txt = await r.text()
  let data: unknown = null
  try { data = txt ? JSON.parse(txt) : null } catch { data = null }
  if (!r.ok) {
    const d = (data as Record<string, unknown>) ?? null
    let msg = d?.detail
    if (Array.isArray(msg)) msg = msg.map((x: { msg?: string; loc?: unknown[] }) => `${(x.loc ?? []).slice(1).join('.')}: ${x.msg}`).join(', ')
    throw new ApiError(r.status, typeof msg === 'string' ? msg : `${r.status} ${r.statusText}`, d)
  }
  return data as T
}

const P = (pid: string) => `/api/projects/${encodeURIComponent(pid)}`
const S = (stem: string) => encodeURIComponent(stem)

export interface CreateBody {
  source: string
  name: string
  owner?: string | null
  desc?: string
  codes?: string[]
  statuses?: Status[]
  stems?: string[]
  limit?: number
  sample?: 'first' | 'random' | 'spread'
  seed?: number
  inherit?: boolean
  with_exemplars?: boolean
  exclude_in_projects?: boolean
  parts?: number
  part_owners?: string[]
  split_by?: 'code' | 'order'
}

export interface SaveBody {
  instances: InstRow[]
  base_rev: string | null
  force?: boolean
  status?: Status
  exemplar?: boolean
  note?: string
}

export interface JobBody {
  kind: JobKind
  stems?: string[]
  include_auto?: boolean
  include_edited?: boolean
  include_done?: boolean
  max_exemplars?: number
  pad?: number
  min_iou?: number
  norm?: boolean
}

export type BulkAction = 'status' | 'code' | 'code_reset' | 'code_class' | 'clear_auto' | 'clear_exemplar'

export const api = {
  info: () => req<Info>('GET', '/api/info'),
  sources: (force = false) => req<{ roots: string[]; items: SourceItem[] }>('GET', `/api/sources${force ? '?force=true' : ''}`),
  sourceInfo: (path: string) => req<SourceInfo>('GET', `/api/sources/info?path=${encodeURIComponent(path)}`),

  projects: () => req<{ items: ProjectMeta[] }>('GET', '/api/projects'),
  create: (b: CreateBody) => req<{ items: ProjectMeta[] }>('POST', '/api/projects', b),
  project: (pid: string) => req<ProjectPayload>('GET', P(pid)),
  patchProject: (pid: string, b: Partial<Pick<ProjectMeta, 'name' | 'owner' | 'desc' | 'archived'>>) => req<ProjectMeta>('PATCH', P(pid), b),
  deleteProject: (pid: string) => req<{ ok: boolean }>('DELETE', P(pid)),
  reload: (pid: string) => req<ProjectPayload>('POST', `${P(pid)}/reload`),
  poll: (pid: string, since: number, stem: string | null, signal?: AbortSignal) => req<PollResult>('POST', `${P(pid)}/poll`, { since, stem }, signal),

  item: (pid: string, stem: string) => req<ItemPayload>('GET', `${P(pid)}/item/${S(stem)}`),
  save: (pid: string, stem: string, b: SaveBody) =>
    req<{ rev: string; row: unknown[]; n: number; src: string; status: Status; exemplar: boolean }>('PUT', `${P(pid)}/item/${S(stem)}`, b),
  patchItem: (pid: string, stem: string, b: { status?: Status; note?: string; exemplar?: false; code?: string; code_reset?: boolean }) =>
    req<{ row: unknown[]; code: string; status: Status; exemplar: boolean }>('PATCH', `${P(pid)}/item/${S(stem)}`, b),
  revert: (pid: string, stem: string) => req<ItemPayload>('POST', `${P(pid)}/item/${S(stem)}/revert`),
  clearAuto: (pid: string, stem: string) => req<ItemPayload>('POST', `${P(pid)}/item/${S(stem)}/clear_auto`),
  bulk: (pid: string, stems: string[], action: BulkAction, value?: string) =>
    req<{ result: Record<string, unknown> & { n: number; changed: number }; rows: unknown[][] }>('POST', `${P(pid)}/bulk`, { stems, action, value }),
  imageUrl: (pid: string, stem: string) => `${P(pid)}/image/${S(stem)}`,
  thumbUrl: (pid: string, stem: string) => `${P(pid)}/thumb/${S(stem)}`,

  op: (pid: string, stem: string, op: string, inst: InstRow, extra?: { line?: number[][]; polys?: number[][][] }) =>
    req<{ masks?: { x: number; y: number; w: number; h: number; rle: string; area: number }[]; polys?: number[][][] }>('POST', `${P(pid)}/ops`, { stem, op, inst, ...extra }),
  sam: (pid: string, b: { stem: string; view: number[] | null; points: number[][]; labels: number[]; box: number[] | null; multimask: boolean; norm: boolean }) =>
    req<SamResult>('POST', `${P(pid)}/sam`, b),

  export: (pid: string, b: { out: string; statuses: Status[]; val_ratio: number; seed: number; copy_mode: string; keep_excluded: boolean; round_name: string | null; overwrite: boolean }) =>
    req<Task>('POST', `${P(pid)}/export`, b),
  task: (tid: string) => req<Task>('GET', `/api/tasks/${tid}`),
  merge: (pid: string, dry_run: boolean, overwrite = false) => req<MergeResult>('POST', `${P(pid)}/merge`, { dry_run, overwrite }),
  browse: (path?: string | null) => req<BrowseResult>('GET', `/api/browse${path ? `?path=${encodeURIComponent(path)}` : ''}`),
  importInspect: (path: string, recursive: boolean, labels_dir: string | null = null) => req<ImportInspect>('POST', '/api/import/inspect', { path, recursive, labels_dir }),
  importStart: (b: { src: string; out: string; recursive: boolean; link_mode: string; labels: string; names: Record<number, string> | null; names_from: string | null; code_from: string; keep_holes: boolean; labels_dir: string | null }) =>
    req<Task>('POST', '/api/import', b),
  uploads: () => req<UploadInfo>('GET', '/api/uploads'),
  uploadStart: (name: string, n_files: number, total_bytes: number) => req<UploadStart>('POST', '/api/uploads', { name, n_files, total_bytes }),
  uploadFinish: (name: string) => req<UploadResult>('POST', `/api/uploads/${encodeURIComponent(name)}/finish`),
  uploadCancel: (name: string) => req<{ ok: boolean }>('DELETE', `/api/uploads/${encodeURIComponent(name)}`),
  /** 파일 하나 (본문 = 파일 내용) */
  uploadPut: async (name: string, rel: string, file: Blob, signal?: AbortSignal) => {
    const headers: Record<string, string> = { 'Content-Type': 'application/octet-stream' }
    if (userName) headers['X-User'] = encodeURIComponent(userName)
    const r = await fetch(`/api/uploads/${encodeURIComponent(name)}/file?path=${encodeURIComponent(rel)}`, { method: 'PUT', headers, body: file, signal })
    if (!r.ok) {
      let msg = `${r.status}`
      try { msg = (await r.json()).detail ?? msg } catch { /* ignore */ }
      throw new ApiError(r.status, msg, null)
    }
  },
  settings: () => req<SettingsPayload>('GET', '/api/settings'),
  saveSettings: (b: Partial<SettingsValues>) => req<SettingsPayload>('PUT', '/api/settings', b),
  writeback: (pid: string, dry_run: boolean, overwrite = false) => req<WritebackResult>('POST', `${P(pid)}/writeback`, { dry_run, overwrite }),
  discussCandidates: () => req<{ items: DiscussCandidate[] }>('GET', '/api/discussions/candidates'),
  createDiscussion: (b: { source: string; pids: string[]; name: string; desc: string; skip_open: boolean }) => req<ProjectMeta>('POST', '/api/discussions', b),

  jobPreview: (pid: string, b: JobBody) => req<JobPreview>('POST', `${P(pid)}/jobs/preview`, b),
  jobSubmit: (pid: string, b: JobBody) => req<Job>('POST', `${P(pid)}/jobs`, b),
  jobs: (pid?: string) => req<JobsOverview>('GET', `/api/jobs${pid ? `?pid=${encodeURIComponent(pid)}` : ''}`),
  jobCancel: (jid: string) => req<Job>('POST', `/api/jobs/${jid}/cancel`),
  jobPause: (on: boolean) => req<JobsOverview>('POST', '/api/jobs/pause', { on }),

  model: (force = false) => req<ModelStatus>('GET', `/api/model${force ? '?force=true' : ''}`),
  modelChoose: (model: string) => req<ModelStatus>('POST', '/api/model/choose', { model }),
  modelAction: (mid: string, act: 'load' | 'unload') => req<unknown>('POST', `/api/model/${encodeURIComponent(mid)}/${act}`),
}
