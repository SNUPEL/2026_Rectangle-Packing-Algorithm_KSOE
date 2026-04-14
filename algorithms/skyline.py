"""
Skyline 패킹 알고리즘 (rectpack 래퍼)

Skyline 알고리즘은 bin 하단부터 쌓아 올린 직사각형들의 상단 윤곽선(skyline)을
추적하며, 새 직사각형을 skyline의 가장 낮은 지점에 배치한다.

사용 전략: Min-Waste Fit with Low Profile (MWFL)
    - MWFL: skyline 세그먼트 위에 배치할 때 낭비 공간(waste)이 최소인 위치를 선택
"""

from typing import List, Tuple
from rectpack import newPacker, PackingMode, SkylineMwfl


def pack_skyline(
    bin_w: int,
    bin_h: int,
    rects: list,
    rotation: bool = False,
) -> List[Tuple[int, int, int, int]]:
    """
    Skyline(MWFL) 알고리즘으로 직사각형들을 bin에 배치한다.

    Args:
        bin_w:    bin 너비
        bin_h:    bin 높이
        rects:    배치할 객체 목록. 각 객체는 .w, .h 속성을 가져야 한다.
        rotation: True이면 90도 회전을 허용한다.

    Returns:
        배치 성공한 직사각형의 (x, y, w, h) 튜플 목록.
        삽입 순서(rects 순서)를 존중하므로 순열마다 다른 배치가 생성된다.
    """
    packer = newPacker(
        mode=PackingMode.Offline,
        pack_algo=SkylineMwfl,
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
