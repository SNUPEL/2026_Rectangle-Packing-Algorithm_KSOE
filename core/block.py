


class Block:
    index: int
    width: int
    height: int
    demand: int
    max_copies: int
    profit: int

    def __init__(self, index, width, height, demand, max_copies, profit):
        self.index = index
        self.width = width
        self.height = height
        self.demand = demand
        self.max_copies = max_copies
        self.profit = profit

