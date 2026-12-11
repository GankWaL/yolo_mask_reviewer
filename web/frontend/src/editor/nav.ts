// 목록·작업 창 등 편집기 밖에서 이미지를 열 때: 편집기가 바뀐 것을 먼저 저장하고 넘어가도록 편집기에 맡긴다.
type Opener = (stem: string) => Promise<void> | void
let opener: Opener | null = null
let saver: (() => Promise<boolean>) | null = null

export function registerEditor(open: Opener | null, save: (() => Promise<boolean>) | null) {
  opener = open
  saver = save
}

export function openStem(stem: string) {
  if (opener) void opener(stem)
}

/** 편집 중인 것을 저장 (일괄 작업 전에). 편집기가 없으면 true */
export async function flushEditor(): Promise<boolean> {
  return saver ? saver() : true
}
