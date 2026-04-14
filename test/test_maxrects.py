from core.block import Block
from core.bay import Bay
from util.parser import Parser
from sim.simulator import Simulator
from util.config import get_cfg
from viz.plotter import Plotter
from algorithms.maxrects import pack_maxrect

if __name__ == "__main__":

    _parser = Parser()
    _simulator = Simulator()
    _plotter = Plotter()
    cfg = get_cfg()

    n_items, bay, blocks = _parser.load_data(cfg.file_directory + "/" + cfg.file_name)

    placed_blocks = pack_maxrect(bay.width, bay.height, blocks, rotation=True)
    _plotter.plot(bay, placed_blocks, method=f"MaxRectsBssf ({bay.width} × {bay.height})")

