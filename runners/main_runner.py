import collections
import logging
import os
import shutil

import numpy as np
import torch
from tqdm import tqdm

from models import CPL
from models.loss import cal_nll_loss, rec_loss, ivc_loss, glance_alignment_Loss, glance_loss
from utils import AverageMeter


def info(msg):
    print(msg)
    logging.info(msg)


class MainRunner:
    def __init__(self, args, log_filename):
        self.args = args
        self._build_dataset()

        self.args['model']['config']['vocab_size'] = self.train_set.vocab_size
        self.args['model']['config']['max_epoch'] = self.args['train']['max_num_epochs']

        self._build_model(verbose=(log_filename is not None))
        self._build_optimizer()
        self.num_updates = 0

    def train(self):
        best_results = None
        for epoch in range(1, self.args['train']['max_num_epochs']+1):
            info('Start Epoch {}'.format(epoch))
            self.model_saved_path = self.args['train']['model_saved_path']
            os.makedirs(self.model_saved_path, mode=0o755, exist_ok=True)
            save_path = os.path.join(self.model_saved_path, 'model-{}.pt'.format(epoch))

            self._train_one_epoch(epoch)
            self._save_model(save_path)
            results = self.eval()
            if best_results is None or results['R@1,mIoU'].avg > best_results['R@1,mIoU'].avg:
                best_results = results
                shutil.copyfile(save_path, os.path.join(self.model_saved_path, 'model-best.pt'))

        info('Best results: ' + ' | '.join(f'{k} {v.avg:.4f}' for k, v in best_results.items()))

    def _train_one_epoch(self, epoch, **kwargs):
        self.model.train()
        for bid, batch in enumerate(self.train_loader, 1):
            self.optimizer.zero_grad()
            net_input = move_to_cuda(batch['net_input'])
            output = self.model(epoch=epoch, **net_input)

            loss, _, best_idx = rec_loss(**output, num_props=self.model.num_props, **self.args['loss'])
            rnk_loss, _ = ivc_loss(**output, num_props=self.model.num_props, **self.args['loss'])
            align_loss, _ = glance_alignment_Loss(**output, best_idx=best_idx, num_props=self.model.num_props)
            gla_loss, _ = glance_loss(**output, best_idx=best_idx, num_props=self.model.num_props, **self.args['loss'])
            loss = loss + rnk_loss + self.args['loss']['align_loss_weight'] * align_loss + self.args['loss']['gla_loss_weight'] * gla_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 10)
            self.optimizer.step()
            self.num_updates += 1
            curr_lr = self.lr_scheduler.step_update(self.num_updates)
            if bid % 50 == 0 or bid == len(self.train_loader):
                info(f'Epoch {epoch}, batch {bid}, lr {curr_lr:.6f}, loss {loss.item():.4f}, '
                     f'alignment {align_loss.item():.4f}, point ranking {gla_loss.item():.4f}')

    @torch.no_grad()
    def eval(self, epoch=0):
        self.model.eval()
        metrics_logger = collections.defaultdict(AverageMeter)
        rng_state = np.random.get_state()
        np.random.seed(self.args.get('seed', 8) + 1)
        try:
            for bid, batch in tqdm(enumerate(self.test_loader, 1), desc='evaluating'):
                durations = np.asarray([item[1] for item in batch['raw']])
                gt = np.asarray([item[2] for item in batch['raw']])

                net_input = move_to_cuda(batch['net_input'])
                output = self.model(epoch=epoch, **net_input)
                bsz = len(durations)
                num_props = self.model.num_props
                k = min(num_props, 5)

                words_mask = output['words_mask'].unsqueeze(1).expand(
                    bsz, num_props, -1
                ).contiguous().view(bsz * num_props, -1)
                words_id = output['words_id'].unsqueeze(1).expand(
                    bsz, num_props, -1
                ).contiguous().view(bsz * num_props, -1)
                nll_loss, _ = cal_nll_loss(output['words_logit'], words_id, words_mask)
                nll_by_prop = nll_loss.view(bsz, num_props)
                sorted_idx = nll_by_prop.argsort(dim=-1)
                gt = gt / durations[:, np.newaxis]
                selected_props = self._build_eval_props(output, bsz, num_props, sorted_idx).cpu().numpy()
                top_n_result = top_n_metric(selected_props[:, :k].transpose(1, 0, 2), gt)
                result = top_1_metric(selected_props[:, 0], gt)
                for key, value in result.items():
                    metrics_logger['R@1,' + key].update(value, bsz)
                for key, value in top_n_result.items():
                    metrics_logger['R@%d,' % k + key].update(value, bsz)
        finally:
            np.random.set_state(rng_state)
        info(' | '.join(f'{k} {v.avg:.4f}' for k, v in metrics_logger.items()))
        return metrics_logger

    def _build_eval_props(self, output, batch_size, num_props, sorted_idx):
        width = output['width'].view(batch_size, num_props).gather(
            index=sorted_idx, dim=-1
        )
        center = output['center'].view(batch_size, num_props).gather(
            index=sorted_idx, dim=-1
        )
        return torch.stack([
            torch.clamp(center - width / 2, min=0),
            torch.clamp(center + width / 2, max=1),
        ], dim=-1)

    def _build_dataset(self):
        import pickle

        from torch.utils.data import DataLoader

        import datasets as da

        args = self.args['dataset']
        cls = getattr(da, args['dataset'], None)
        with open(args['vocab_path'], 'rb') as fp:
            vocab = pickle.load(fp)
        self.train_set = cls(data_path=args['train_data'], vocab=vocab, args=args)
        self.test_set = cls(data_path=args['test_data'], vocab=vocab, args=args)
        info('train: {} samples, test: {} samples'.format(len(self.train_set), len(self.test_set)))
        batch_size = self.args['train']['batch_size']
        eval_batch_size = self.args['train'].get('eval_batch_size', batch_size)

        def worker_init_fn(worker_id):
            def set_seed(seed):
                import random

                import numpy as np
                import torch

                random.seed(seed)
                np.random.seed(seed + 1)
                torch.manual_seed(seed + 3)
                torch.cuda.manual_seed(seed + 4)
                torch.cuda.manual_seed_all(seed + 4)

            set_seed(8 + worker_id)

        loader_args = self.args['train'].get('dataloader', {})
        train_num_workers = loader_args.get('num_workers', 2)
        pin_memory = loader_args.get('pin_memory', False)
        persistent_workers = loader_args.get('persistent_workers', train_num_workers > 0)
        prefetch_factor = loader_args.get('prefetch_factor', 2)

        train_loader_kwargs = {
            'batch_size': batch_size,
            'shuffle': True,
            'collate_fn': self.train_set.collate_data,
            'num_workers': train_num_workers,
            'pin_memory': pin_memory,
            'worker_init_fn': worker_init_fn,
        }
        if train_num_workers > 0:
            train_loader_kwargs['persistent_workers'] = persistent_workers
            train_loader_kwargs['prefetch_factor'] = prefetch_factor

        self.train_loader = DataLoader(self.train_set, **train_loader_kwargs)
        self.test_loader = DataLoader(
            self.test_set, batch_size=eval_batch_size, shuffle=False,
            collate_fn=self.test_set.collate_data, num_workers=0,
        )

    def _build_model(self, verbose=True):
        model_config = self.args['model']
        self.model = CPL(model_config['config']).cuda()

        total_num = sum(p.numel() for p in self.model.parameters())
        trainable_num = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        if verbose:
            print('Total:', total_num, 'Trainable:', trainable_num)

    def _build_optimizer(self):
        from optimizers import AdamOptimizer
        from optimizers.lr_schedulers import InverseSquareRootSchedule

        parameters = list(filter(lambda p: p.requires_grad, self.model.parameters()))
        args = self.args['train']["optimizer"]
        self.optimizer = AdamOptimizer(args, parameters)
        self.lr_scheduler = InverseSquareRootSchedule(args, self.optimizer)

    def _save_model(self, path):
        state_dict = {
            'num_updates': self.num_updates,
            'config': self.args,
            'model_parameters': self.model.state_dict(),
        }
        torch.save(state_dict, path)
        info('save model to {}, num_updates {}.'.format(path, self.num_updates))

    def _load_model(self, path):
        state_dict = torch.load(path)
        self.num_updates = state_dict['num_updates']
        self.lr_scheduler.step_update(self.num_updates)
        parameters = state_dict['model_parameters']
        self.model.load_state_dict(parameters)
        info('load model from {}, num_updates {}.'.format(path, self.num_updates))


def calculate_IoU_batch(i0, i1):
    union = (np.min(np.stack([i0[0], i1[0]], 0), 0), np.max(np.stack([i0[1], i1[1]], 0), 0))
    inter = (np.max(np.stack([i0[0], i1[0]], 0), 0), np.min(np.stack([i0[1], i1[1]], 0), 0))
    iou = 1.0 * (inter[1] - inter[0] + 1e-10) / (union[1] - union[0] + 1e-10)
    iou[union[1] - union[0] < -1e-5] = 0
    iou[iou < 0] = 0.0
    return iou


def top_n_metric(preds, label):
    """Use the highest IoU across proposals for each example in the batch."""
    result = {}
    bsz = preds[0].shape[0]
    top_iou = []
    for pred in preds:
        iou = calculate_IoU_batch((pred[:, 0], pred[:, 1]), (label[:, 0], label[:, 1]))
        top_iou.append(iou)
    iou = np.max(np.stack(top_iou, 1), 1)
    result['mIoU'] = np.mean(iou)
    for i in range(1, 10, 2):
        result['IoU@0.{}'.format(i)] = 1.0 * np.sum(iou >= i / 10) / bsz
    return result


def top_1_metric(pred, label):
    result = {}
    bsz = pred.shape[0]
    iou = calculate_IoU_batch((pred[:, 0], pred[:, 1]), (label[:, 0], label[:, 1]))
    result['mIoU'] = np.mean(iou)
    for i in range(1, 10, 2):
        result['IoU@0.{}'.format(i)] = 1.0 * np.sum(iou >= i / 10) / bsz
    return result


def apply_to_sample(f, sample):
    if len(sample) == 0:
        return {}

    def _apply(x):
        if torch.is_tensor(x):
            return f(x)
        elif isinstance(x, dict):
            return {
                key: _apply(value)
                for key, value in x.items()
            }
        elif isinstance(x, list):
            return [_apply(x) for x in x]
        else:
            return x

    return _apply(sample)


def move_to_cuda(sample):
    def _move_to_cuda(tensor):
        return tensor.cuda(non_blocking=True)

    return apply_to_sample(_move_to_cuda, sample)
