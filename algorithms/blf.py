from dataclasses import dataclass
from typing import List, Optional, Tuple

@dataclass(frozen=True)
class Rect:
    """배치할 직사각형 입력 데이터. 불변(frozen) 객체로, 알고리즘 실행 중 변경되지 않는다."""
    w: int       # 너비
    h: int       # 높이
    rid: int = -1  # 직사각형 식별자 (기본값 -1은 미지정)

@dataclass
class PlacedRect:
    """bin 위에 실제로 배치된 직사각형. 위치·크기·회전 여부를 포함한다."""
    x: int          # 배치된 좌측 하단 x 좌표
    y: int          # 배치된 좌측 하단 y 좌표
    w: int          # 배치 시 너비 (회전 적용 후)
    h: int          # 배치 시 높이 (회전 적용 후)
    rid: int        # 원본 Rect의 식별자
    rotated: bool = False  # 90도 회전 여부

@dataclass
class FreeRect:
    """아직 사용되지 않은 빈 공간을 나타내는 직사각형."""
    x: int   # 빈 공간 좌측 하단 x 좌표
    y: int   # 빈 공간 좌측 하단 y 좌표
    w: int   # 빈 공간 너비
    h: int   # 빈 공간 높이

def _fits_in_free(fr: FreeRect, w: int, h: int) -> bool:
    """
    주어진 크기(w, h)의 직사각형이 free rect 안에 들어갈 수 있는지 확인한다.
    너비와 높이 모두 free rect 이하여야 배치 가능하다.
    """
    return w <= fr.w and h <= fr.h

def _rect_intersect(a: FreeRect, b: PlacedRect) -> bool:
    """
    free rect(a)와 배치된 직사각형(b)이 겹치는지 확인한다.
    한 축이라도 완전히 분리되면 교차하지 않는다(AABB 교차 판정).
    free rect를 분할해야 하는지 판단할 때 사용된다.
    """
    return not (b.x + b.w <= a.x or a.x + a.w <= b.x or b.y + b.h <= a.y or a.y + a.h <= b.y)

def _contained(a: FreeRect, b: FreeRect) -> bool:
    """
    free rect(a)가 다른 free rect(b) 안에 완전히 포함되는지 확인한다.
    a의 네 꼭짓점이 모두 b 안에 있으면 True를 반환한다.
    가지치기(_prune_free_rects)에서 중복 공간을 제거할 때 사용된다.
    """
    return (a.x >= b.x and a.y >= b.y and a.x + a.w <= b.x + b.w and a.y + a.h <= b.y + b.h)

def _split_free_rect(fr: FreeRect, pr: PlacedRect) -> List[FreeRect]:
    """
    배치된 직사각형(pr)이 free rect(fr)와 겹칠 때, 남은 빈 공간을 최대 4개의
    free rect로 분할한다(MaxRects 스타일).

    겹치지 않으면 원본 free rect를 그대로 반환한다.
    겹치는 경우 상(Above)/하(Below)/좌(Left)/우(Right) 방향으로 각각 잔여 공간을
    계산하고, 크기가 0보다 큰 것만 결과에 추가한다.

    예시 (fr 안에 pr이 배치된 경우):
        ┌──────────────┐  ← fr
        │    Above     │
        ├────┬────┬────┤
        │Left│ pr │Right│
        ├────┴────┴────┤
        │    Below     │
        └──────────────┘
    """
    if not _rect_intersect(fr, pr):
        return [fr]

    out: List[FreeRect] = []
    fx, fy, fw, fh = fr.x, fr.y, fr.w, fr.h
    px, py, pw, ph = pr.x, pr.y, pr.w, pr.h

    # Above: pr 상단과 fr 상단 사이의 공간
    top = (fy + fh) - (py + ph)
    if top > 0:
        out.append(FreeRect(fx, py + ph, fw, top))

    # Below: fr 하단과 pr 하단 사이의 공간
    bottom = py - fy
    if bottom > 0:
        out.append(FreeRect(fx, fy, fw, bottom))

    # Left: fr 좌측과 pr 좌측 사이의 공간
    left = px - fx
    if left > 0:
        out.append(FreeRect(fx, fy, left, fh))

    # Right: pr 우측과 fr 우측 사이의 공간
    right = (fx + fw) - (px + pw)
    if right > 0:
        out.append(FreeRect(px + pw, fy, right, fh))

    return out

def _prune_free_rects(frees: List[FreeRect]) -> List[FreeRect]:
    """
    free rect 목록에서 다른 free rect에 완전히 포함된 것을 제거한다.

    _split_free_rect 후 생성된 목록에는 서로 중복되는 free rect가 존재할 수 있다.
    포함된 free rect는 독립적인 배치 후보로서 의미가 없으므로 제거해 목록을 정리한다.
    또한 너비 또는 높이가 0인 빈 공간도 함께 제거한다.
    """
    pruned: List[FreeRect] = []
    for i, a in enumerate(frees):
        contained = False
        for j, b in enumerate(frees):
            if i != j and _contained(a, b):
                contained = True
                break
        if not contained and a.w > 0 and a.h > 0:
            pruned.append(a)
    return pruned

def pack_blf(
    bin_w: int,
    bin_h: int,
    rects: List[Rect],
    rotation: bool = True,
) -> List[PlacedRect]:
    """
    BLF(Bottom-Left Fill) 알고리즘으로 직사각형들을 bin에 배치한다.

    각 직사각형에 대해 현재 free rect 목록의 모든 bottom-left 코너를 후보로 검사하고,
    가장 아래(y 최소) → 가장 왼쪽(x 최소) → 가장 작은 free rect 순으로 배치 위치를 결정한다.
    배치 후 해당 free rect들을 분할·가지치기해 다음 배치를 위한 빈 공간 목록을 갱신한다.

    Args:
        bin_w:    bin의 너비
        bin_h:    bin의 높이
        rects:    배치할 Rect 목록 (입력 순서대로 처리됨)
        rotation: True이면 90도 회전을 허용해 더 많은 배치 후보를 검토한다

    Returns:
        배치에 성공한 PlacedRect 목록. 배치 실패한 직사각형은 경고를 출력하고 건너뛴다.
    """
    placed: List[PlacedRect] = []
    # bin 전체를 하나의 free rect로 초기화
    free_rects: List[FreeRect] = [FreeRect(0, 0, bin_w, bin_h)]

    for r in rects:
        best_place: Optional[PlacedRect] = None
        best_fr_idx: int = -1

        # 후보: 모든 free rect의 (x,y) (bottom-left)에 넣어보기
        for i, fr in enumerate(free_rects):
            orientations = [(r.w, r.h, False)]
            if rotation and (r.w != r.h):
                orientations.append((r.h, r.w, True))  # 90도 회전 후보 추가

            for (w, h, rot) in orientations:
                if not _fits_in_free(fr, w, h):
                    continue

                cand = PlacedRect(fr.x, fr.y, w, h, r.rid, rot)

                # BLF 선택: (y,x) 우선. 동률이면 더 "타이트한 free rect"를 선호(옵션)
                # 여기서는 (y,x, free_area)로 tie-break
                score = (cand.y, cand.x, fr.w * fr.h)
                if best_place is None:
                    best_place, best_fr_idx, best_score = cand, i, score
                else:
                    if score < best_score:
                        best_place, best_fr_idx, best_score = cand, i, score

        if best_place is None:
            print(f"BLF: rect id={r.rid} ({r.w}x{r.h}) placement failed, skipping.")
            continue   # free_rects를 변경하지 않고 다음 직사각형으로 넘어감

        placed.append(best_place)

        # 배치된 직사각형과 겹치는 free rect를 분할해 빈 공간 목록 갱신
        new_frees: List[FreeRect] = []
        for fr in free_rects:
            new_frees.extend(_split_free_rect(fr, best_place))

        # 중복·포함된 free rect 제거
        free_rects = _prune_free_rects(new_frees)

    return placed
