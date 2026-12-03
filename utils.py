import json


def load_json(filename):
    with open(filename, encoding='utf8') as fr:
        return json.load(fr)


class AverageMeter(object):
    """Track the current value and weighted average."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
