import h5py
import numpy as np

from datasets.base import BaseDataset, build_collate_data


class CharadesSTA(BaseDataset):
    def __init__(self, data_path, vocab, args, **kwargs):
        self._feature_file = None
        super().__init__(data_path, vocab, args, **kwargs)
        self.collate_fn = build_collate_data(args['max_num_frames'], args['max_num_words'],
                                             args['frame_dim'], args['word_dim'])

    def _get_feature_file(self):
        if self._feature_file is None:
            feature_path = self.args['feature_path']
            self._feature_file = h5py.File(feature_path, 'r')
        return self._feature_file

    def _load_frame_features(self, vid):
        fr = self._get_feature_file()
        return np.asarray(fr[vid]).astype(np.float32)

    def collate_data(self, samples):
        return self.collate_fn(samples)
