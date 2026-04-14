from core.block import Block
from core.bay import Bay
from util.parser import Parser
from sim.simulator import Simulator
from util.config import get_cfg

if __name__ == "__main__":

    _parser = Parser()
    _simulator = Simulator()
    cfg = get_cfg()

    n_items, bay, blocks = _parser.load_data(cfg.file_directory + "/" + cfg.file_name)

