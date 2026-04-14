
from core.bay import Bay
from core.block import Block


class Parser:
    def __init__(self):
        pass

    def load_data(self, path):
        _blocks: List[block] = []
        with open(path, 'r') as f:
            lines = [line.strip() for line in f if line.strip()]

        n_items = int(lines[0])
        container_w, container_h = map(int, lines[1].split())

        _bay = Bay(container_w, container_h)

        for line in lines[2:]:
            index, width, height, demand, max_copies, profit = map(int, line.split())

            _blocks.append(
                Block(index, width, height, demand, max_copies, profit)
            )

        print(f"number of items: {n_items}")
        print(f"bay size: {_bay.width}, {_bay.height}")
        for block in _blocks:
            block: Block
            print(f"block info "
                  f"| index: {block.index} "
                  f"| width: {block.width} "
                  f"| height: {block.height} "
                  f"| demand: {block.demand} "
                  f"| max_copies: {block.max_copies} "
                  f"| profit: {block.profit}")

        return n_items, _bay, _blocks
