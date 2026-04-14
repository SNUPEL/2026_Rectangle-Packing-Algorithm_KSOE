
from core.block import Block
from core.bay import Bay
from util.parser import Parser
from sim.simulator import Simulator
from util.config import get_cfg
from viz.plotter import Plotter
from algorithms.blf import *


if __name__ == "__main__":

    _parser = Parser()
    _simulator = Simulator()
    _plotter = Plotter()
    cfg = get_cfg()

    n_items, bay, blocks = _parser.load_data(cfg.file_directory + "/" + cfg.file_name)

    rects = [Rect(b.width, b.height, b.index) for b in blocks]

    placed_blocks = pack_blf(bay.width, bay.height, rects, rotation=True)

    _plotter.plot(bay, [(b.x, b.y, b.w, b.h) for b in placed_blocks], method=f"BLF ({bay.width} × {bay.height})")

