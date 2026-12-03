import torch.nn as nn

from models.transformer.decoder import TransformerDecoder


class DualTransformer(nn.Module):
    def __init__(self, d_model, num_heads, num_decoder_layers1, num_decoder_layers2, dropout=0.0):
        super().__init__()
        self.decoder1 = TransformerDecoder(num_decoder_layers1, d_model, num_heads, dropout)
        self.decoder2 = TransformerDecoder(num_decoder_layers2, d_model, num_heads, dropout)

    def forward(self, src1, src_mask1, src2, src_mask2, decoding, gauss_weight=None):
        assert decoding in [1, 2]
        if decoding == 1:
            enc_out = self.decoder2(None, None, src2, src_mask2)
            out = self.decoder1(enc_out, src_mask2, src1, src_mask1)
        elif decoding == 2:
            enc_out = self.decoder1(None, None, src1, src_mask1, tgt_gauss_weight=gauss_weight)
            out = self.decoder2(enc_out, src_mask1, src2, src_mask2, src_gauss_weight=gauss_weight)

        return out
