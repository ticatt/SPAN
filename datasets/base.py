import nltk
import numpy as np
import torch
from torch.utils.data import Dataset

from utils import load_json


class BaseDataset(Dataset):
    def __init__(self, data_path, vocab, args, **kwargs):
        self.vocab = vocab
        self.args = args
        self.data = load_json(data_path)
        self.max_num_frames = args['max_num_frames']
        self.max_num_words = args['max_num_words']
        self.data_len = len(self.data[0])
        self._text_cache = [None] * len(self.data)

        self.keep_vocab = dict()
        for w, _ in vocab['counter'].most_common(args['vocab_size']):
            self.keep_vocab[w] = self.vocab_size

    def _load_frame_features(self, vid):
        raise NotImplementedError

    def _sample_frame_features(self, frames_feat):
        num_clips = self.num_clips
        keep_idx = np.arange(0, num_clips + 1) / num_clips * len(frames_feat)
        keep_idx = np.round(keep_idx).astype(np.int64)
        keep_idx[keep_idx >= len(frames_feat)] = len(frames_feat) - 1
        frames_feat1 = []
        for j in range(num_clips):
            s, e = keep_idx[j], keep_idx[j + 1]
            assert s <= e
            if s == e:
                frames_feat1.append(frames_feat[s])
            else:
                frames_feat1.append(frames_feat[s:e].mean(axis=0))
        return np.stack(frames_feat1, 0)

    @property
    def num_clips(self):
        return self.max_num_frames

    @property
    def vocab_size(self):
        return len(self.keep_vocab) + 1

    def __len__(self):
        return len(self.data)

    def _parse_item(self, index):
        if self.data_len == 6:
            vid, duration, timestamps, sentence, glance, debiased = self.data[index]
            if isinstance(debiased, list):
                sentence = debiased[0]
            else:
                sentence = debiased
        else:
            vid, duration, timestamps, sentence, debiased = self.data[index]
            sentence = debiased
            glance = None
        duration = float(duration)
        return vid, duration, timestamps, sentence, glance

    def _build_text_sample(self, index):
        cached = self._text_cache[index]
        if cached is not None:
            return cached

        vid, duration, timestamps, sentence, glance = self._parse_item(index)
        weights = []
        words = []
        for word, tag in nltk.pos_tag(nltk.tokenize.word_tokenize(sentence)):
            word = word.lower()
            if word in self.keep_vocab:
                weights.append(2 if any(t in tag for t in ('NN', 'VB', 'JJ', 'RB')) else 1)
                words.append(word)
        words_id = [self.keep_vocab[w] for w in words]
        if not words:
            raise ValueError(f'No vocabulary tokens in {vid}: {sentence}')
        words_feat = [self.vocab['id2vec'][self.vocab['w2id'][words[0]]].astype(np.float32)]
        words_feat.extend([self.vocab['id2vec'][self.vocab['w2id'][w]].astype(np.float32) for w in words])

        cached = {
            'vid': vid,
            'duration': duration,
            'timestamps': timestamps,
            'sentence': sentence,
            'glance': glance,
            'words_feat': words_feat,
            'words_id': words_id,
            'weights': weights,
        }
        self._text_cache[index] = cached
        return cached

    def __getitem__(self, index):
        text_sample = self._build_text_sample(index)
        frames_feat = self._sample_frame_features(self._load_frame_features(text_sample['vid']))

        sample = {
            'frames_feat': frames_feat,
            'words_feat': text_sample['words_feat'],
            'words_id': text_sample['words_id'],
            'weights': text_sample['weights'],
            'raw': [
                text_sample['vid'],
                text_sample['duration'],
                text_sample['timestamps'],
                text_sample['sentence'],
            ],
        }
        if text_sample['glance'] is not None:
            sample['glance'] = text_sample['glance']

        return sample


def build_collate_data(max_num_frames, max_num_words, frame_dim, word_dim):
    def collate_samples(samples):
        bsz = len(samples)
        batch = {
            'raw': [sample['raw'] for sample in samples],
        }

        frames_len = []
        words_len = []

        for i, sample in enumerate(samples):
            frames_len.append(min(len(sample['frames_feat']), max_num_frames))
            words_len.append(min(len(sample['words_id']), max_num_words))

        frames_feat = np.zeros([bsz, max_num_frames, frame_dim]).astype(np.float32)
        words_feat = np.zeros([bsz, max(words_len) + 1, word_dim]).astype(np.float32)
        words_id = np.zeros([bsz, max(words_len)]).astype(np.int64)
        weights = np.zeros([bsz, max(words_len)]).astype(np.float32)
        for i, sample in enumerate(samples):
            frames_feat[i, :len(sample['frames_feat'])] = sample['frames_feat']
            keep = min(len(sample['words_feat']), words_feat.shape[1])
            words_feat[i, :keep] = sample['words_feat'][:keep]
            keep = min(len(sample['words_id']), words_id.shape[1])
            words_id[i, :keep] = sample['words_id'][:keep]
            keep = min(len(sample['weights']), weights.shape[1])
            tmp = np.exp(sample['weights'][:keep])
            weights[i, :keep] = tmp / np.sum(tmp)

        glances = None
        if samples and all('glance' in sample and sample['glance'] is not None for sample in samples):
            glances = []
            for sample in samples:
                glances.append(sample['glance'])
            glances = torch.from_numpy(np.asarray(glances).astype(np.float32))

        batch.update({
            'net_input': {
                'frames_feat': torch.from_numpy(frames_feat),
                'frames_len': torch.from_numpy(np.asarray(frames_len)),
                'words_feat': torch.from_numpy(words_feat),
                'words_id': torch.from_numpy(words_id),
                'weights': torch.from_numpy(weights),
                'words_len': torch.from_numpy(np.asarray(words_len)),
                'glances': glances,
            }
        })
        return batch

    return collate_samples
