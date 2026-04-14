"""
Guillotine 패킹 알고리즘 (rectpack 래퍼)

Guillotine 알고리즘은 bin의 여유 공간을 단일 직선 절단(guillotine cut)으로
분할해 직사각형을 배치한다.

사용 전략: Best Short Side Fit + Short Axis Split (BSSF-SAS)
    - BSSF: 삽입할 직사각형과 여유 공간의 짧은 변 차이가 최소인 공간을 선택
    - SAS:  배치 후 잔여 공간을 짧은 축 방향으로 절단
"""

from typing import List, Tuple
from rectpack import newPacker, PackingMode, GuillotineBssfSas


def pack_guillotine(
    bin_w: int,
    bin_h: int,
    rects: list,
    rotation: bool = False,
) -> List[Tuple[int, int, int, int]]:
    """
    Guillotine(BSSF-SAS) 알고리즘으로 직사각형들을 bin에 배치한다.

    Args:
        bin_w:    bin 너비
        bin_h:    bin 높이
        rects:    배치할 객체 목록. 각 객체는 .w, .h 속성을 가져야 한다.
        rotation: True이면 90도 회전을 허용한다 (rectpack 지원 시).

    Returns:
        배치 성공한 직사각형의 (x, y, w, h) 튜플 목록.
        삽입 순서(rects 순서)를 존중하므로 순열마다 다른 배치가 생성된다.
    """
    packer = newPacker(
        mode=PackingMode.Offline,
        pack_algo=GuillotineBssfSas,
        rotation=rotation,
    )
    packer.add_bin(bin_w, bin_h)
    for r in rects:
        packer.add_rect(int(r.w), int(r.h))
    packer.pack()

    result: List[Tuple[int, int, int, int]] = []
    for abin in packer:
        for rect in abin:
            result.append((rect.x, rect.y, rect.width, rect.height))
    return result
