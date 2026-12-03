# Copyright (c) 2017-present, Facebook, Inc.
# All rights reserved.
#
# This source code is licensed under the license found in the LICENSE file in
# the root directory of this source tree. An additional grant of patent rights
# can be found in the PATENTS file in the same directory.

from .fairseq_lr_scheduler import FairseqLRScheduler


class InverseSquareRootSchedule(FairseqLRScheduler):
    """Warm up linearly, then decay the learning rate as the inverse square root of the update count."""

    def __init__(self, args, optimizer):
        super().__init__(None, optimizer)
        warmup_end_lr = optimizer.lr
        if args['warmup_init_lr'] < 0:
            warmup_init_lr = warmup_end_lr
        self.warmup_init_lr = args['warmup_init_lr']
        self.warmup_updates = args['warmup_updates']

        self.lr_step = (warmup_end_lr - self.warmup_init_lr) / self.warmup_updates

        # Match the decay curve to the learning rate at the end of warmup.
        self.decay_factor = warmup_end_lr * self.warmup_updates**0.5

        self.lr = self.warmup_init_lr
        self.optimizer.set_lr(self.lr)

    @staticmethod
    def add_args(parser):
        """Add arguments to the parser for this LR scheduler."""
        # fmt: off
        parser.add_argument('--warmup-updates', default=4000, type=int, metavar='N',
                            help='warmup the learning rate linearly for the first N updates')
        parser.add_argument('--warmup-init-lr', default=-1, type=float, metavar='LR',
                            help='initial learning rate during warmup phase; default is args.lr')
        # fmt: on

    def step(self, epoch, val_loss=None):
        """Record validation loss and return the current learning rate."""
        super().step(epoch, val_loss)
        return self.optimizer.get_lr()

    def step_update(self, num_updates):
        """Update the learning rate after each update."""
        if num_updates < self.warmup_updates:
            self.lr = self.warmup_init_lr + num_updates*self.lr_step
        else:
            self.lr = self.decay_factor * num_updates**-0.5
        self.optimizer.set_lr(self.lr)
        return self.lr
