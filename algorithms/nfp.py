import numpy as np
import matplotlib.pyplot as plt
import matplotlib.path as mpath
from typing import List
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import unary_union, triangulate

# 다각형 타입 별칭: shape (N, 2) numpy 배열
Poly = np.ndarray


# ─────────────────────────────────────────────────────────
# Step 1: REFLECT
# ─────────────────────────────────────────────────────────

def reflect(poly: Poly) -> Poly:
    """
    다각형 B를 원점 기준으로 반사한다 (B' = -B).

    NFP 계산에서 B를 뒤집어 Minkowski 합의 의미를
    "B의 참조점이 A 위를 미끄러지는 궤적"으로 변환하기 위해 사용된다.

    Args:
        poly: 반사할 다각형의 꼭짓점 배열 (N, 2)
    Returns:
        반사된 다각형 꼭짓점 배열 (N, 2)
    """
    return -poly


# ─────────────────────────────────────────────────────────
# Step 2: 볼록성 판별 (is_convex)
# ─────────────────────────────────────────────────────────

def is_convex(poly: Poly) -> bool:
    """
    다각형이 볼록(convex)인지 확인한다.

    연속된 세 꼭짓점의 외적(cross product) 부호가 일관되면 볼록 다각형이다.
    외적이 0인 경우(공선점)는 부호 판단에서 제외하고, 부호 전환이 발생하면 오목으로 판단한다.

    Args:
        poly: 꼭짓점 배열 (N, 2)
    Returns:
        볼록이면 True, 오목이면 False
    """
    n = len(poly)
    sign = None
    for i in range(n):
        o = poly[i]
        a = poly[(i + 1) % n]
        b = poly[(i + 2) % n]
        # 외적: (a - o) × (b - a)
        cross = (a[0] - o[0]) * (b[1] - a[1]) - (a[1] - o[1]) * (b[0] - a[0])
        if cross != 0:
            s = 1 if cross > 0 else -1
            if sign is None:
                sign = s
            elif sign != s:
                return False
    return True


# ─────────────────────────────────────────────────────────
# Step 3: MINKOWSKI_SUM (볼록 다각형 전용)
# ─────────────────────────────────────────────────────────

def _ensure_ccw(poly: Poly) -> Poly:
    """
    다각형 꼭짓점을 반시계 방향(CCW) 순서로 정렬한다.
    Shoelace formula로 면적 부호를 확인해 시계 방향이면 뒤집는다.
    Minkowski 합 알고리즘이 CCW 순서를 가정하기 때문에 필요하다.
    """
    n = len(poly)
    area = sum(
        poly[i][0] * poly[(i + 1) % n][1] - poly[(i + 1) % n][0] * poly[i][1]
        for i in range(n)
    )
    return poly if area > 0 else poly[::-1]


def _bottom_left_idx(poly: Poly) -> int:
    """
    다각형에서 y가 가장 작은(같으면 x가 가장 작은) 꼭짓점 인덱스를 반환한다.
    Minkowski 합 에지 병합의 시작점으로 사용된다.
    """
    idx = 0
    for i in range(1, len(poly)):
        if (poly[i][1] < poly[idx][1] or
                (poly[i][1] == poly[idx][1] and poly[i][0] < poly[idx][0])):
            idx = i
    return idx


def minkowski_sum_convex(A: Poly, B: Poly) -> Poly:
    """
    두 볼록 다각형의 Minkowski 합을 계산한다 (에지 병합 알고리즘).

    알고리즘:
        1. 두 다각형을 CCW로 정렬하고, 각각의 최하단 꼭짓점에서 출발한다.
        2. 현재 에지의 각도(극각)가 더 작은 쪽 에지를 먼저 따라 이동한다.
           → 에지의 외적이 양수: A의 에지가 먼저 / 음수: B의 에지가 먼저 / 0: 동시 이동
        3. A와 B의 에지를 모두 순회할 때까지 반복한다.

    Args:
        A: 볼록 다각형 A의 꼭짓점 배열 (N, 2)
        B: 볼록 다각형 B의 꼭짓점 배열 (M, 2)
    Returns:
        Minkowski 합 다각형의 꼭짓점 배열
    """
    A = _ensure_ccw(np.array(A, dtype=float))
    B = _ensure_ccw(np.array(B, dtype=float))

    na, nb = len(A), len(B)
    ia = _bottom_left_idx(A)
    ib = _bottom_left_idx(B)

    result = [A[ia] + B[ib]]
    i, j = 0, 0

    while i < na or j < nb:
        # 다음 에지 벡터 계산 (순환 인덱스)
        ea = A[(ia + i + 1) % na] - A[(ia + i) % na]
        eb = B[(ib + j + 1) % nb] - B[(ib + j) % nb]

        # 외적으로 에지 순서 결정
        cross = ea[0] * eb[1] - ea[1] * eb[0]

        if i >= na:
            # A 에지 소진 → B 에지만 이동
            step = eb
            j += 1
        elif j >= nb:
            # B 에지 소진 → A 에지만 이동
            step = ea
            i += 1
        elif cross > 0:
            step = ea
            i += 1
        elif cross < 0:
            step = eb
            j += 1
        else:
            # 에지가 평행: 두 에지를 동시에 병합
            step = ea + eb
            i += 1
            j += 1

        result.append(result[-1] + step)

    # 시작점과 끝점이 일치하므로 마지막 꼭짓점 제거
    return np.array(result[:-1])


# ─────────────────────────────────────────────────────────
# Step 6–7: CONVEX_DECOMPOSE
# ─────────────────────────────────────────────────────────

def convex_decompose(poly: Poly) -> List[Poly]:
    """
    오목(concave) 다각형을 볼록 다각형들의 목록으로 분해한다.

    Shapely의 Delaunay 삼각 분할을 사용한다. 삼각형은 항상 볼록이므로
    오목 다각형에 대해서도 올바른 볼록 분해를 보장한다.
    삼각 분할 후 원본 다각형과 교차하지 않는 외부 삼각형은 제거한다.

    Args:
        poly: 분해할 다각형의 꼭짓점 배열 (N, 2)
    Returns:
        볼록 다각형(삼각형) 꼭짓점 배열의 목록
    """
    shapely_poly = Polygon(poly)
    triangles = triangulate(shapely_poly)

    result: List[Poly] = []
    for tri in triangles:
        # 원본 다각형 내부에 속하는 삼각형만 유지
        if shapely_poly.contains(tri) or shapely_poly.buffer(1e-8).contains(tri):
            coords = np.array(tri.exterior.coords[:-1])  # 닫힌 좌표의 마지막 중복 꼭짓점 제거
            result.append(coords)

    return result


# ─────────────────────────────────────────────────────────
# Step 14–15: UNION + OUTER_BOUNDARY
# ─────────────────────────────────────────────────────────

def _outer_boundary(S) -> Poly:
    """
    Shapely 다각형(Polygon 또는 MultiPolygon)에서 외부 경계를 추출한다.

    MultiPolygon인 경우 면적이 가장 큰 구성 요소의 외곽선을 반환한다.
    내부 홀(hole)은 제외하고 외곽 윤곽선(exterior)만 반환한다.

    Args:
        S: Shapely Polygon 또는 MultiPolygon
    Returns:
        외부 경계 꼭짓점 배열 (N, 2)
    """
    if isinstance(S, MultiPolygon):
        outer = max(S.geoms, key=lambda g: g.area)
    else:
        outer = S
    return np.array(outer.exterior.coords[:-1])


# ─────────────────────────────────────────────────────────
# 메인: compute_nfp
# ─────────────────────────────────────────────────────────

def compute_nfp(A: Poly, B: Poly) -> Poly:
    """
    NFP(No-Fit Polygon)를 계산한다.

    B의 참조점(원점)이 NFP 경계 위에 있을 때 B는 A에 접하고,
    NFP 내부에 있을 때 B는 A와 겹친다.

    의사코드 단계별 구현:
        Line  1: B' ← REFLECT(B)          → reflect()
        Line  2: 볼록 여부 확인             → is_convex()
        Line  3: MINKOWSKI_SUM(A, B')      → minkowski_sum_convex()
        Line  4: BOUNDARY(S) 반환
        Line  6: CONVEX_DECOMPOSE(A)       → convex_decompose()
        Line  7: CONVEX_DECOMPOSE(B')      → convex_decompose()
        Line 11: MINKOWSKI_SUM(Ai, Bj)    → minkowski_sum_convex()
        Line 14: UNION(𝒮)                  → shapely unary_union
        Line 15: OUTER_BOUNDARY 반환       → _outer_boundary()

    Args:
        A: 고정 다각형의 꼭짓점 배열 (N, 2)
        B: 이동 다각형의 꼭짓점 배열 (M, 2)
    Returns:
        NFP 경계 꼭짓점 배열 (K, 2)
    """
    A = np.array(A, dtype=float)
    B = np.array(B, dtype=float)

    # Line 1: B' ← REFLECT(B)
    B_ref = reflect(B)

    # Line 2–4: 둘 다 볼록이면 Minkowski 합의 경계가 곧 NFP
    if is_convex(A) and is_convex(B_ref):
        S = minkowski_sum_convex(A, B_ref)
        return S

    # Line 6–7: 볼록 분해
    decomp_A: List[Poly] = convex_decompose(A)   # 𝒜
    decomp_B: List[Poly] = convex_decompose(B_ref)  # ℬ

    # Line 8–13: 모든 (Ai, Bj) 쌍의 Minkowski 합 수집
    mink_sums = []
    for Ai in decomp_A:
        for Bj in decomp_B:
            mink = minkowski_sum_convex(Ai, Bj)
            if len(mink) >= 3:
                poly_shape = Polygon(mink)
                if poly_shape.is_valid and not poly_shape.is_empty:
                    mink_sums.append(poly_shape)

    if not mink_sums:
        raise RuntimeError("Minkowski 합 결과가 없습니다. 입력 다각형을 확인하세요.")

    # Line 14: S ← UNION(𝒮)
    S = unary_union(mink_sums)

    # Line 15: OUTER_BOUNDARY(S) 반환
    return _outer_boundary(S)


# ─────────────────────────────────────────────────────────
# 시각화
# ─────────────────────────────────────────────────────────

def plot_nfp(poly_a: Poly, poly_b: Poly, nfp_poly: Poly, test_points: list):
    """
    고정 다각형 A, NFP 경계, 테스트 위치의 이동 다각형 B를 시각화한다.

    테스트 포인트가 NFP 내부에 있으면 B가 A와 겹치는 것(Overlap)을 의미하고,
    외부에 있으면 안전한 위치(Safe)임을 나타낸다.

    Args:
        poly_a:      고정 다각형 A의 꼭짓점 배열
        poly_b:      이동 다각형 B의 꼭짓점 배열 (참조점=원점 기준)
        nfp_poly:    compute_nfp로 계산된 NFP 경계 꼭짓점 배열
        test_points: B의 참조점 테스트 좌표 목록
    """
    fig, ax = plt.subplots(figsize=(8, 8))

    # 고정 도형 A
    ax.add_patch(plt.Polygon(poly_a, closed=True, color='skyblue',
                             alpha=0.5, label='Fixed Polygon A'))

    # NFP 경계
    ax.add_patch(plt.Polygon(nfp_poly, closed=True, color='green',
                             fill=False, linestyle='--', linewidth=2,
                             label='NFP Boundary'))

    # 테스트 포인트별 이동 도형 B
    colors = ['red', 'orange', 'purple', 'brown']
    path_nfp = mpath.Path(np.vstack([nfp_poly, nfp_poly[0]]))  # 닫힌 경로

    for i, pt in enumerate(test_points):
        pt = np.array(pt)
        b_coords = poly_b + pt  # B를 참조점만큼 이동
        is_inside = path_nfp.contains_point(pt)
        status = "Overlap" if is_inside else "Safe"

        ax.add_patch(plt.Polygon(b_coords, closed=True,
                                 color=colors[i % len(colors)], alpha=0.3,
                                 label=f'B at {tuple(pt)} ({status})'))
        ax.plot(pt[0], pt[1], 'o', color=colors[i % len(colors)])

    all_pts = np.vstack([poly_a, nfp_poly])
    margin = 1.5
    ax.set_xlim(all_pts[:, 0].min() - margin, all_pts[:, 0].max() + margin)
    ax.set_ylim(all_pts[:, 1].min() - margin, all_pts[:, 1].max() + margin)
    ax.set_aspect('equal')
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(loc='upper right', fontsize='small')
    ax.set_title("NFP Simulation")

    plt.savefig('nfp_simulation.png')
    print("Plot saved as nfp_simulation.png")


# ─────────────────────────────────────────────────────────
# 입력 데이터 클래스
# ─────────────────────────────────────────────────────────

class Rectangle:
    """패킹할 직사각형. 참조점(reference point)은 좌측 하단 꼭짓점(0, 0)으로 정의한다."""
    def __init__(self, w: float, h: float):
        self.w = w
        self.h = h

    def __repr__(self):
        return f"Rectangle({self.w}×{self.h})"


def rect_to_poly(w: float, h: float, x: float = 0.0, y: float = 0.0) -> Poly:
    """
    직사각형을 다각형 꼭짓점 배열(CCW)로 변환한다.
    참조점(x, y)은 좌측 하단 꼭짓점이며, 기본값은 원점(0, 0)이다.
    """
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=float)


# ─────────────────────────────────────────────────────────
# NFP 기반 패킹
# ─────────────────────────────────────────────────────────

def _ifp_rect(bin_w: float, bin_h: float, rw: float, rh: float) -> Poly:
    """
    bin 안에서 직사각형(rw×rh)의 참조점이 위치할 수 있는 IFP(Inner Fit Polygon)를 반환한다.

    IFP = 직사각형이 bin 경계를 벗어나지 않으면서 참조점이 이동 가능한 영역.
    참조점이 좌측 하단이므로 IFP의 x 범위: [0, bin_w - rw], y 범위: [0, bin_h - rh].
    """
    return np.array([
        [0,           0          ],
        [bin_w - rw,  0          ],
        [bin_w - rw,  bin_h - rh ],
        [0,           bin_h - rh ],
    ], dtype=float)


def pack_with_nfp(
    bin_w: float,
    bin_h: float,
    rects: List[Rectangle],
) -> List[tuple]:
    """
    NFP를 이용해 직사각형들을 bin에 순서대로 배치한다.

    각 직사각형에 대해:
      1. IFP로 bin 내 유효 영역을 구한다.
      2. 이미 배치된 직사각형 각각과의 NFP를 계산한다.
      3. 유효 영역에서 모든 NFP 내부를 차감해 충돌 없는 배치 후보를 구한다.
      4. 후보 영역의 꼭짓점 중 (y, x)가 최소인 위치(BL-heuristic)를 선택한다.

    Args:
        bin_w:  bin 너비
        bin_h:  bin 높이
        rects:  배치할 Rectangle 목록

    Returns:
        배치 결과 목록: (x, y, w, h) 튜플의 리스트
    """
    from shapely.geometry import Point

    placed: List[tuple] = []   # (x, y, w, h)

    for rect in rects:
        rw, rh = rect.w, rect.h

        if rw > bin_w or rh > bin_h:
            print(f"  [SKIP] {rect} - bin size exceeded")
            continue

        # Step 1: IFP (참조점 유효 영역)
        ifp = Polygon(_ifp_rect(bin_w, bin_h, rw, rh))
        valid = ifp

        # Step 2–3: 배치된 직사각형마다 NFP를 계산하고 유효 영역에서 차감
        for px, py, pw, ph in placed:
            # A = 이미 배치된 직사각형 (실제 위치), B = 새 직사각형 (원점 기준)
            A_poly = rect_to_poly(pw, ph, px, py)
            B_poly = rect_to_poly(rw, rh)
            nfp = compute_nfp(A_poly, B_poly)

            # NFP 내부(경계 제외)를 유효 영역에서 차감
            nfp_shape = Polygon(nfp).buffer(-1e-8)   # 경계 접촉은 허용
            valid = valid.difference(nfp_shape)

            if valid.is_empty:
                break

        if valid.is_empty:
            print(f"  [FAIL] {rect} - no valid placement found")
            continue

        # Step 4: 유효 영역 꼭짓점 중 BL(y→x 최소) 위치 선택
        geoms = list(valid.geoms) if isinstance(valid, MultiPolygon) else [valid]
        candidates = []
        for geom in geoms:
            candidates.extend(geom.exterior.coords)

        candidates.sort(key=lambda p: (round(p[1], 8), round(p[0], 8)))

        best = None
        for cx, cy in candidates:
            pt = Point(cx, cy)
            if valid.contains(pt) or valid.boundary.distance(pt) < 1e-6:
                best = (cx, cy)
                break

        if best is None:
            print(f"  [FAIL] {rect} - no BL candidate found")
            continue

        bx, by = best
        placed.append((bx, by, rw, rh))
        print(f"  {rect} → ({bx:.2f}, {by:.2f})")

    return placed


# ─────────────────────────────────────────────────────────
# 데모 실행
# ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    # ── 입력 데이터 ──────────────────────────────────────
    bin_width, bin_height = 10, 6
    rect_list = [
        Rectangle(6, 3),
        Rectangle(4, 3),
        Rectangle(4, 2),
        Rectangle(3, 2),
        Rectangle(3, 1),
    ]

    print(f"Bin: {bin_width} × {bin_height}  (면적 {bin_width * bin_height})")
    print(f"Rectangles: {rect_list}")
    print()
    print("배치 결과:")

    placed = pack_with_nfp(bin_width, bin_height, rect_list)

    total_area = sum(w * h for _, _, w, h in placed)
    utilization = total_area / (bin_width * bin_height) * 100
    print(f"\n총 배치 면적: {total_area} / {bin_width * bin_height}")
    print(f"공간 활용률:  {utilization:.1f}%")

    # ── 시각화 ────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(12, 7))

    # bin 경계
    ax.add_patch(plt.Polygon(
        [[0, 0], [bin_width, 0], [bin_width, bin_height], [0, bin_height]],
        closed=True, fill=False, edgecolor='black', linewidth=2, label='Bin'
    ))

    colors = plt.cm.Set3(np.linspace(0, 1, len(placed)))
    for i, (x, y, w, h) in enumerate(placed):
        poly = [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]
        ax.add_patch(plt.Polygon(
            poly, closed=True, color=colors[i], alpha=0.75,
            label=f'Rect {i + 1}: {w}×{h}  @({x:.1f}, {y:.1f})'
        ))
        ax.text(x + w / 2, y + h / 2, f'{int(w)}×{int(h)}',
                ha='center', va='center', fontsize=10, fontweight='bold')

    ax.set_xlim(-0.5, bin_width + 0.5)
    ax.set_ylim(-0.5, bin_height + 0.5)
    ax.set_aspect('equal')
    ax.grid(True, linestyle=':', alpha=0.5)
    ax.legend(loc='upper right', fontsize='small')
    ax.set_title(
        f"NFP-based Rectangle Packing  |  Bin: {bin_width}×{bin_height}"
        f"  |  Utilization: {utilization:.1f}%"
    )

    plt.tight_layout()
    plt.savefig('nfp_simulation.png')
    print("\nPlot saved as nfp_simulation.png")
