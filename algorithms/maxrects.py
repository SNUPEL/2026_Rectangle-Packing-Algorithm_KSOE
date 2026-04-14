
from rectpack import newPacker, PackingMode, MaxRectsBssf, SkylineMwfl



def pack_maxrect(bay_width, bay_height, blocks, rotation=True):
    packer = newPacker(
        mode=PackingMode.Offline,
        pack_algo=MaxRectsBssf,
        rotation=rotation)

    packer.add_bin(bay_width, bay_height)

    for block in blocks:
        packer.add_rect(*(block.width, block.height))

    packer.pack()

    allocated_blocks = []
    for abin in packer:
        for rect in abin:
            x, y, w, h = rect.x, rect.y, rect.width, rect.height
            allocated_blocks.append((x, y, w, h))

    return allocated_blocks