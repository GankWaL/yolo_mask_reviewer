import { useStore } from '../store'
import { Dialog, Kbd } from './ui'

const KEYS: [string, [string, string][]][] = [
  ['이동·판정', [
    ['A / D', '이전 / 다음 이미지 (PgUp / PgDn 도) — 바뀐 것은 저절로 저장'],
    ['Space', '확정 + 다음'],
    ['X', '제외 + 다음'],
    ['I', '경계 + 다음 — 클래스 분류가 애매함 (나중에 모아서 같이 논의, 메모에 헷갈린 클래스를 적어 두면 좋음)'],
    ['W', '보류(미검수)로'],
    ['R', '★ 대표 지정/해제 (지금 라벨을 편집본으로 고정)'],
    ['Ctrl+S', '저장'],
    ['Ctrl+Z / Ctrl+Shift+Z', '되돌리기 / 다시'],
  ]],
  ['도구', [
    ['V', '선택 — 클릭으로 인스턴스, 빈 곳 드래그로 화면 이동'],
    ['B / E', '브러시 / 지우개 — 브러시는 오른쪽 버튼이 지우기, [ ] 크기'],
    ['P', '폴리곤 — 클릭 점, Enter·더블클릭·첫 점 채우기, Ctrl+Enter·오른쪽 클릭 빼기'],
    ['M', '완드 — 비슷한 밝기 영역 (왼쪽 더하기 / 오른쪽 빼기)'],
    ['S', 'SAM — 왼쪽 포함 점 · 오른쪽 제외 점 · 드래그 상자 → Enter 더하기 · Ctrl+Enter 빼기 · Shift+Enter 교체 · Alt+Enter 새 인스턴스 · Tab 다른 후보'],
    ['T', '꼭짓점 — 드래그 이동, 변 클릭 추가, 오른쪽 클릭 삭제 (관통 구멍은 유지)'],
    ['K', '자르기 — 선을 찍고 Enter → 선택한 인스턴스를 둘로'],
  ]],
  ['인스턴스', [
    ['N', '새 인스턴스 (다음에 칠하는 것)'],
    ['Tab / Shift+Tab', '다음 / 이전 인스턴스'],
    ['Del / Backspace', '선택 인스턴스 삭제'],
    ['C', '선택 인스턴스 비우기'],
    ['G', 'GrabCut 보정'],
    ['J', '클래스 → 제품코드'],
    ['Q', '제품코드 마스크만 남기기'],
    ['L', '최대 마스크만 남기기'],
    ['1 ~ 9', '클래스 0~8 (선택 인스턴스가 있으면 그 클래스를 바꿈)'],
  ]],
  ['보기', [
    ['휠 / 휠 클릭·Ctrl+드래그', '확대 / 화면 이동'],
    ['F', '화면 맞춤'],
    ['Z', '선택 인스턴스로 확대'],
    ['H / O', '채움 / 외곽선'],
    ['U', '밝게 (×2.4)'],
  ]],
]

export function HelpDialog() {
  const open = useStore((s) => s.helpOpen)
  const setOpen = useStore((s) => s.setHelpOpen)
  return (
    <Dialog open={open} onOpenChange={setOpen} title="도움말 · 단축키" width={760}
      description="데스크톱 검수 도구(PyQt)와 같은 단축키입니다. 한글 입력 상태에서도 됩니다.">
      <div className="grid grid-cols-2 gap-x-6 gap-y-4">
        {KEYS.map(([title, rows]) => (
          <div key={title}>
            <div className="mb-1.5 text-xs font-semibold">{title}</div>
            <div className="flex flex-col gap-1">
              {rows.map(([k, d]) => (
                <div key={k} className="flex gap-2 text-[11px] leading-snug">
                  <span className="w-32 shrink-0 text-right"><Kbd>{k}</Kbd></span>
                  <span className="text-muted">{d}</span>
                </div>
              ))}
            </div>
          </div>
        ))}
      </div>
      <div className="mt-5 rounded-lg bg-hover p-3 text-[11px] leading-relaxed text-muted">
        <b className="text-fg">작업 흐름</b> — ① 새 프로젝트로 원본에서 내 몫을 떼어 냄 (여러 명이면 나눠서) ② 제품마다 한 장을 고쳐 ★ 대표(R) 지정
        ③ 자동 라벨 → ★ 대표 전파로 나머지를 채움 (공용 GPU 대기열) ④ 목록을 "자동: 원본과 차이 큰 것" 순으로 훑으며 고치고 Space 로 확정
        ⑤ 클래스가 애매한 것은 경계(I)로 두고 넘어감 → 다 같이 홈의 "모아서 논의하기"로 한 프로젝트에 모아 보며 정하고 "원래 프로젝트로 돌려보내기"
        ⑥ 원본에 반영 또는 YOLO 로 내보내기. 같은 프로젝트를 여러 명이 열어도 되지만, 같은 이미지를 동시에 고치면 나중에 저장하는 사람에게 덮어쓸지 묻습니다.
      </div>
    </Dialog>
  )
}
