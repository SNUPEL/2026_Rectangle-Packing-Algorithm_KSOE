"""
패킹 알고리즘 벤치마크 모듈

지원 알고리즘: BLF, Guillotine, Skyline, MaxRects, NFP
입력 rect_list의 모든 순열(permutation)에 대해 패킹을 수행하고
결과를 저장하거나 Colab 인라인으로 그리드 뷰로 표시한다.

파일 이름 형식 (save=True):
    {output_root}/{algorithm_name}/perm_{rect1}_{rect2}_..._{rectN}.png

사용 예시:
    from sim.benchmark import Rectangle, run_packing_benchmark

    rect_list = [Rectangle(6,3), Rectangle(4,3), Rectangle(4,2),
                 Rectangle(3,2), Rectangle(3,1)]

    # 로컬 저장
    run_packing_benchmark(10, 6, rect_list, 'BLF', save=True)

    # Colab 인라인 표시 (24개씩 페이지 분할, 6열 그리드)
    run_packing_benchmark(10, 6, rect_list, 'BLF', save=False)
    run_packing_benchmark(10, 6, rect_list, 'BLF', save=False, cols=4, page_size=16)
"""

import os
import sys
import itertools
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm

# ── 프로젝트 루트를 경로에 추가 (Colab 포함 어디서 실행해도 동작) ───────
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from algorithms.blf import pack_blf, Rect as _BlfRect
from algorithms.guillotine import pack_guillotine
from algorithms.skyline import pack_skyline
from algorithms.maxrects import pack_maxrect
from algorithms.nfp import pack_with_nfp

# 공통 결과 타입: (x, y, w, h) 튜플의 목록
PlacedResult = List[Tuple[float, float, float, float]]


# ── 공통 입력 타입 ────────────────────────────────────────────────────────

@dataclass
class Rectangle:
    """
    벤치마크 공통 입력 타입.
    모든 알고리즘 어댑터가 이 타입을 입력으로 받는다.
    각 알고리즘 내부의 전용 타입으로 변환은 어댑터 함수가 담당한다.
    """
    w: float
    h: float

    def __repr__(self) -> str:
        return f"{int(self.w)}x{int(self.h)}"

    def __hash__(self):
        return hash((self.w, self.h))


# ── 알고리즘 어댑터 ───────────────────────────────────────────────────────

def _run_blf(bin_w: float, bin_h: float, rects: List[Rectangle]) -> PlacedResult:
    """
    BLF(Bottom-Left Fill) 어댑터.
    blf.py의 pack_blf를 호출하고, PlacedRect 목록을 (x,y,w,h) 튜플로 변환한다.
    rid는 입력 순서 인덱스로 부여한다.
    """
    blf_rects = [_BlfRect(w=int(r.w), h=int(r.h), rid=i) for i, r in enumerate(rects)]
    placed = pack_blf(int(bin_w), int(bin_h), blf_rects, rotation=False)
    return [(p.x, p.y, p.w, p.h) for p in placed if p is not None]


def _run_guillotine(bin_w: float, bin_h: float, rects: List[Rectangle]) -> PlacedResult:
    """
    Guillotine(BSSF-SAS) 어댑터.
    guillotine.py의 pack_guillotine을 호출한다.
    """
    return pack_guillotine(int(bin_w), int(bin_h), rects, rotation=False)


def _run_skyline(bin_w: float, bin_h: float, rects: List[Rectangle]) -> PlacedResult:
    """
    Skyline(MWFL) 어댑터.
    skyline.py의 pack_skyline을 호출한다.
    """
    return pack_skyline(int(bin_w), int(bin_h), rects, rotation=False)


def _run_maxrects(bin_w: float, bin_h: float, rects: List[Rectangle]) -> PlacedResult:
    """
    MaxRects(BSSF) 어댑터.
    maxrects.py의 pack_maxrect를 호출한다.
    Block 인터페이스 대신 .w/.h를 가진 공통 Rectangle을 그대로 전달한다.
    pack_maxrect 내부에서 block.width, block.height를 참조하므로
    width/height 속성을 추가한 래퍼 객체를 생성한다.
    """
    class _RectAdapter:
        def __init__(self, r: Rectangle):
            self.width = int(r.w)
            self.height = int(r.h)

    adapted = [_RectAdapter(r) for r in rects]
    return pack_maxrect(int(bin_w), int(bin_h), adapted, rotation=False)


def _run_nfp(bin_w: float, bin_h: float, rects: List[Rectangle]) -> PlacedResult:
    """
    NFP(No-Fit Polygon) 어댑터.
    nfp.py의 pack_with_nfp를 호출한다.
    Rectangle 타입이 .w/.h를 공유하므로 직접 전달 가능하다.
    """
    placed = pack_with_nfp(bin_w, bin_h, rects)
    return [(x, y, w, h) for x, y, w, h in placed]


# 알고리즘 이름 → (정규화된 표시명, 실행 함수) 매핑
_ALGO_REGISTRY = {
    'BLF':        ('BLF',        _run_blf),
    'GUILLOTINE': ('Guillotine', _run_guillotine),
    'SKYLINE':    ('Skyline',    _run_skyline),
    'MAXRECTS':   ('MaxRects',   _run_maxrects),
    'NFP':        ('NFP',        _run_nfp),
}


# ── 공통 그리기 헬퍼 ─────────────────────────────────────────────────────

def _draw_packing(
    ax,
    bin_w: float,
    bin_h: float,
    placed: PlacedResult,
    perm_label: str,
    perm_index: int,
) -> None:
    """
    하나의 패킹 결과를 주어진 axes에 그린다.
    save 모드와 display 모드 모두 이 함수를 공유한다.

    Args:
        ax:         그릴 대상 matplotlib Axes
        bin_w/h:    bin 크기
        placed:     배치 결과 (x, y, w, h) 목록
        perm_label: 순열 레이블 ("6x3_4x3_...")
        perm_index: 순열 번호 (1-based)
    """
    # bin 경계
    ax.add_patch(plt.Polygon(
        [[0, 0], [bin_w, 0], [bin_w, bin_h], [0, bin_h]],
        closed=True, fill=False, edgecolor='black', linewidth=1.5,
    ))

    n = max(len(placed), 1)
    colors = cm.Set3(np.linspace(0, 1, n))
    total_area = 0

    for i, (x, y, w, h) in enumerate(placed):
        ax.add_patch(plt.Rectangle(
            (x, y), w, h,
            facecolor=colors[i], edgecolor='dimgray', linewidth=0.8, alpha=0.85,
        ))
        ax.text(
            x + w / 2, y + h / 2, f'{int(w)}x{int(h)}',
            ha='center', va='center', fontsize=6, fontweight='bold',
        )
        total_area += w * h

    util = total_area / (bin_w * bin_h) * 100

    ax.set_xlim(-0.2, bin_w + 0.2)
    ax.set_ylim(-0.2, bin_h + 0.2)
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(
        f'#{perm_index}  {util:.0f}%\n{perm_label}',
        fontsize=6, pad=3,
    )


# ── 메인 벤치마크 함수 ────────────────────────────────────────────────────

def run_packing_benchmark(
    bin_width: float,
    bin_height: float,
    rect_list: List[Rectangle],
    algorithm_name: str,
    save: bool = True,
    output_root: str = 'results',
    cols: int = 6,
    page_size: int = 24,
) -> None:
    """
    지정한 알고리즘으로 rect_list의 모든 순열에 대해 패킹을 수행하고
    결과를 저장하거나 Colab 인라인 그리드로 표시한다.

    Args:
        bin_width:      bin 너비
        bin_height:     bin 높이
        rect_list:      패킹할 Rectangle 목록.
                        이 목록의 모든 순열(n! 개)을 실행한다.
        algorithm_name: 'BLF' | 'Guillotine' | 'Skyline' | 'MaxRects' | 'NFP'
                        (대소문자 구분 없음)
        save:           True  → PNG 파일로 저장 (output_root 하위 알고리즘 폴더)
                        False → Colab 인라인 그리드 뷰로 표시 (page_size개씩 분할)
        output_root:    저장 모드일 때 최상위 폴더 (기본값: 'results').
                        Colab: '/content/results' 등
        cols:           표시 모드일 때 그리드 열 수 (기본값: 6)
        page_size:      표시 모드일 때 한 페이지에 표시할 순열 수 (기본값: 24)
    """
    key = algorithm_name.upper()
    if key not in _ALGO_REGISTRY:
        raise ValueError(
            f"Unsupported algorithm: '{algorithm_name}'. "
            f"Available: {[k.title() for k in _ALGO_REGISTRY]}"
        )
    algo_display, run_fn = _ALGO_REGISTRY[key]

    # 모든 순열 생성 (중복 제거 후 정렬)
    all_perms = sorted(
        {perm for perm in itertools.permutations(rect_list)},
        key=lambda p: str(p),
    )
    n_perms = len(all_perms)

    print(f"[{algo_display}]  bin={bin_width}x{bin_height}  "
          f"rects={len(rect_list)}  permutations={n_perms}")

    # ── 모든 순열에 대해 패킹 실행 ─────────────────────────────────────
    results: List[Tuple[str, int, PlacedResult]] = []  # (label, index, placed)
    fail = 0

    for idx, perm in enumerate(all_perms, 1):
        perm_list = list(perm)
        perm_label = '_'.join(str(r) for r in perm_list)

        try:
            placed = run_fn(bin_width, bin_height, perm_list)
            results.append((perm_label, idx, placed))
        except Exception as e:
            print(f"  [{idx:3d}/{n_perms}] FAIL  {perm_label}  -> {e}")
            fail += 1

    success = len(results)

    # ── 저장 모드 ─────────────────────────────────────────────────────
    if save:
        save_dir = os.path.join(output_root, algo_display)
        os.makedirs(save_dir, exist_ok=True)
        print(f"  Saving to: {os.path.abspath(save_dir)}")

        for perm_label, idx, placed in results:
            fig, ax = plt.subplots(figsize=(9, 5))
            _draw_packing(ax, bin_width, bin_height, placed, perm_label, idx)
            ax.set_xticks(range(0, int(bin_width) + 1))
            ax.set_yticks(range(0, int(bin_height) + 1))
            ax.tick_params(labelsize=7)
            fig.suptitle(
                f'[{algo_display}]  #{idx}/{n_perms}  order: {perm_label}',
                fontsize=10,
            )
            plt.tight_layout()
            plt.savefig(
                os.path.join(save_dir, f"perm_{perm_label}.png"),
                dpi=120,
            )
            plt.close(fig)

    # ── 표시 모드 (Colab 인라인) ──────────────────────────────────────
    else:
        # page_size개씩 나눠 그리드 페이지를 만들어 plt.show() 호출
        for page_start in range(0, success, page_size):
            batch = results[page_start: page_start + page_size]
            n_batch = len(batch)
            n_rows = (n_batch + cols - 1) // cols

            # 서브플롯 크기: bin 가로세로 비율을 유지한 작은 셀
            cell_w = 2.8
            cell_h = cell_w * (bin_height / bin_width) + 0.7  # 제목 공간 포함
            fig, axes = plt.subplots(
                n_rows, cols,
                figsize=(cell_w * cols, cell_h * n_rows),
            )
            # axes를 항상 2D 배열로 다루기 위해 reshape
            axes = np.array(axes).reshape(n_rows, cols)

            for i, (perm_label, idx, placed) in enumerate(batch):
                r, c = divmod(i, cols)
                _draw_packing(axes[r, c], bin_width, bin_height, placed, perm_label, idx)

            # 사용하지 않는 빈 셀 숨기기
            for j in range(n_batch, n_rows * cols):
                r, c = divmod(j, cols)
                axes[r, c].set_visible(False)

            page_end = page_start + n_batch
            fig.suptitle(
                f'[{algo_display}]  permutations {page_start + 1} - {page_end}'
                f'  /  {n_perms}',
                fontsize=11, fontweight='bold', y=1.01,
            )
            plt.tight_layout()
            plt.show()

    print(f"[{algo_display}] done - success {success} / fail {fail} / total {n_perms}\n")


# ── 데모 실행 ─────────────────────────────────────────────────────────────

if __name__ == '__main__':
    bin_width, bin_height = 10, 6
    rect_list = [
        Rectangle(6, 3),
        Rectangle(4, 3),
        Rectangle(4, 2),
        Rectangle(3, 2),
        Rectangle(3, 1),
    ]

    # 로컬 저장 모드
    for algo in ['BLF', 'Guillotine', 'Skyline', 'MaxRects', 'NFP']:
        run_packing_benchmark(bin_width, bin_height, rect_list, algo, save=True)
