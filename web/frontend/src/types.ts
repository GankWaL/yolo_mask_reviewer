/** discuss = 경계: 클래스 분류가 애매해 여럿이 같이 보고 정할 이미지 */
export type Status = 'pending' | 'ok' | 'reject' | 'discuss'

export interface Summary { n: number; ok: number; pending: number; reject: number; discuss?: number; exemplars: number }

export interface ProjectMeta {
  id: string
  name: string
  owner: string
  created: string
  created_by: string
  source: string
  desc: string
  archived: boolean
  inherit: boolean
  part: [number, number] | null
  group: string | null
  n_images: number
  n_refs?: number
  scope: Record<string, unknown>
  merges: { at: string; by: string; applied: number; conflicts: number; overwrite: boolean }[]
  /** discuss = 경계 이미지를 여러 프로젝트에서 모은 논의 프로젝트 */
  kind?: 'discuss'
  origins?: Record<string, { name: string; owner: string; n: number }>
  writebacks?: { at: string; by: string; applied: number; pairs: number; conflicts: number; overwrite: boolean }[]
  summary?: Summary
  viewers?: Record<string, string | null>
  last_activity?: string
}

/** 목록 한 줄 — 서버는 배열로 보내고(ROW_KEYS) 화면에서 객체로 바꾼다 */
export interface Row {
  stem: string
  status: Status
  src: 'r' | 'a' | 'o'          // 편집본 / 자동 / 원본
  ex: number                    // ★ 대표
  code: string
  ocode: string                 // 코드를 고쳤으면 원래 코드
  asrc: string                  // 자동 라벨 출처
  score: number | null
  diff: number | null
  note: string
  flags: string
  split: string
  upd: string
  by: string
}

export interface ProjectPayload {
  meta: ProjectMeta
  summary: Summary
  names: Record<string, string>
  keep_holes: boolean
  dropped_names: string[]
  version: number
  viewers: Record<string, string | null>
  keys: string[]
  rows: unknown[][]
  missing_images?: MissingImages
  relinked?: number
}

/** 원본 파일이 없는(깨진 링크) 이미지 */
export interface MissingImages { n: number; of: number; sampled: boolean; example: string | null; target: string | null }

export interface PollResult {
  version: number
  reset: boolean
  rows: unknown[][]
  viewers: Record<string, string | null>
  busy: string[]
  summary: Summary
}

export interface InstRow { cls: number; x: number; y: number; w: number; h: number; rle: string; area?: number }

export interface ItemPayload {
  stem: string
  w: number
  h: number
  rev: string
  src: string                  // reviewed / auto / original / none
  status: Status
  note: string
  exemplar: boolean
  code: string
  orig_code: string
  code_changed: boolean
  model_code: string | null
  info: Record<string, string>
  has_auto: boolean
  auto: { source?: string; at?: string; n?: number; diff?: number; score?: number; ref?: string; model?: string; by?: string } | null
  edited: boolean
  has_original: boolean
  n_exemplars_code: number
  train_round: string | null
  train_split: string | null
  train_exclude: boolean | null
  refine_reasons: string[] | null
  updated: string | null
  by: string | null
  discussed_in?: string | null
  origins?: { id: string; name: string | null; owner: string | null }[]
  instances: InstRow[]
  viewers: string[]
}

export interface SourceItem { path: string; root: string; rel: string; n_images: number; has_state: boolean; has_labels: boolean; mtime: number }

export interface SourceInfo {
  path: string
  n: number
  names: Record<string, string>
  keep_holes: boolean
  statuses: Record<Status, number>
  codes: { code: string; n: number; ok: number; pending: number; reject: number; discuss: number; ex: number }[]
  n_edited: number
  n_auto: number
  n_in_projects: number
  missing_images?: MissingImages
  projects: { id: string; name: string; owner: string; n_images: number; archived: boolean }[]
}

export interface ModelInfo {
  id: string
  name: string
  kind: string
  available: boolean
  reason: string
  state: 'loaded' | 'unloaded' | 'loading' | 'error' | string
  error: string | null
  vram_mb?: number
  video_loaded?: boolean
  waiting?: { interactive: number; batch: number; busy: boolean }
  avg_embed_ms?: number
  avg_predict_ms?: number
  avg_propagate_ms?: number
}

export interface ModelStatus {
  url: string
  setting: string
  ok: boolean
  error?: string | null
  active: string | null
  active_reason: string | null
  features: string[]
  gpus?: { index: number; name: string; free_mb: number; total_mb: number }[]
  models: ModelInfo[]
}

export interface Info {
  data_roots: string[]
  projects_root: string
  users: string[]
  model: { ok: boolean; active: string | null; active_reason: string | null; features: string[]; error: string | null; setting: string }
  statuses: Status[]
  copy_modes: string[]
  config_path: string
}

export interface SamCand { x: number; y: number; w: number; h: number; rle: string; area: number; score: number | null }
export interface SamResult { candidates: SamCand[]; model: string; crop: number[]; scale: number; ms: number }

export type JobKind = 'sam_box' | 'propagate' | 'holes'
export interface Job {
  id: string
  pid: string
  project: string
  user: string
  kind: JobKind
  label: string
  params: Record<string, unknown>
  done: number
  total: number
  state: 'queued' | 'running' | 'done' | 'error' | 'cancelled'
  created: string
  started: number | null
  finished: number | null
  spent: number
  errors: number
  last_error: string | null
  last_info: string | null
  stats: Record<string, number>
  eta_s?: number | null
  share?: number
  resumed?: boolean
  cancelled_by?: string
}
export interface JobsOverview {
  jobs: Job[]
  paused: boolean
  paused_by: string | null
  current: { job: string; stem: string; since: number } | null
  active_users: string[]
  queued_images: number
}
export interface JobPreview {
  n: number
  skipped: Record<string, number>
  model: string | null
  ok: boolean
  reason: string | null
  queue_images: number
  queue_users: string[]
}

export interface Task {
  id: string
  name: string
  user: string
  pid: string | null
  state: 'running' | 'done' | 'error'
  i: number
  n: number
  result: Record<string, unknown> | null
  error: string | null
}

export interface MergeResult {
  apply: number
  conflicts: number
  missing: number
  apply_stems: string[]
  conflict_stems: string[]
  applied: number
  dry_run: boolean
}

export interface WritebackResult extends MergeResult {
  undecided: number
  projects: { id: string; name?: string; owner?: string; apply: number; conflicts: number; missing?: boolean }[]
}

export interface DiscussCandidate {
  source: string
  n: number
  n_new: number
  projects: { id: string; name: string; owner: string; n: number; n_new: number }[]
  discussions: { id: string; name: string; owner: string; summary?: Summary; created: string }[]
}

export interface BrowseDir { name: string; path: string; n_images: number; n_dirs: number; is_dataset: boolean }
export interface BrowseResult { path: string | null; parent: string | null; roots: string[]; dirs: BrowseDir[]; n_images: number; is_dataset?: boolean }

export interface ImportInspect {
  path: string
  n_images: number
  truncated: boolean
  is_dataset: boolean
  folders: { dir: string; n: number }[]
  n_folders: number
  n_labels_est: number
  n_masks_est: number
  sampled: boolean
  n_code_from_stem: number
  prefixed: boolean
  names_file: string | null
  names: Record<string, string>
  examples: { rel: string; stem: string }[]
  folder_codes: string[]
  default_out: string
  splits: Record<string, number>
  labels_dir: ImportLabelsMatch | null
  suggest_labels_dir: string | null
  out_hidden_in: string | null
  n_broken: number
  broken_sampled: boolean
  broken_example: { image: string; target: string } | null
}
export interface ImportLabelsMatch {
  dir: string; n_files: number; n_matched: number; n_txt: number; n_png: number
  n_images_without: number; n_labels_without: number; n_ambiguous: number
  examples: { image: string; label: string | null }[]
}
export interface ImportResult {
  out: string; n_images: number; prefixed: boolean; n_yolo: number; n_mask: number; n_none: number; n_mask_unreadable: number
  n_boxes: number; n_bad_lines: number; n_instances: number; names: Record<string, string>; missing_names: number[]; n_code: number
  labels_dir: string | null; n_labels_unused: number | null; splits: Record<string, number>; n_broken: number
}

export interface UploadPending { name: string; by: string; n_files: number; n_received: number; total_bytes: number; bytes_received: number; started: string; touched: string; idle_s: number }
export interface UploadInfo { base: string; pending: UploadPending[]; max_file: number; exts: string[] }
export interface UploadStart { name: string; dest: string; have: Record<string, number>; resumed: boolean }
export interface UploadResult { path: string; n_files: number; n_images: number; bytes: number; is_dataset: boolean; has_state: boolean; missing: number }

export interface SettingsValues {
  listen_host: string; listen_port: number; data_roots: string[]; scan_depth: number; projects_root: string; import_root: string
  settings_editable: boolean; cache_dir: string; model_url: string; model_timeout_s: number; model: string; model_prefs: string[]
}
export interface SettingsPayload {
  values: SettingsValues
  resolved: { data_roots: string[]; projects_root: string; import_root: string; cache_dir: string }
  editable: string[]
  env_locked: string[]
  settings_editable: boolean
  config_path: string
  updated: { by?: string; at?: string; keys?: string[] }
}
