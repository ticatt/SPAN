import torch
import torch.nn.functional as F


def cal_nll_loss(logit, idx, mask, weights=None):
    eps = 0.1
    acc = (logit.max(dim=-1)[1]==idx).float()
    mean_acc = (acc * mask).sum() / mask.sum()

    logit = logit.log_softmax(dim=-1)
    nll_loss = -logit.gather(dim=-1, index=idx.unsqueeze(-1)).squeeze(-1)
    smooth_loss = -logit.sum(dim=-1)
    nll_loss = (1 - eps) * nll_loss + eps / logit.size(-1) * smooth_loss
    if weights is None:
        nll_loss = nll_loss.masked_fill(mask == 0, 0)
        nll_loss = nll_loss.sum(dim=-1) / mask.sum(dim=-1)
    else:
        nll_loss = (nll_loss * weights).sum(dim=-1)

    return nll_loss.contiguous(), mean_acc


def rec_loss(words_logit, words_id, words_mask, num_props, glances, gauss_left, gauss_right, ref_words_logit=None, glance_words_logit=None, **kwargs):
    bsz = words_logit.size(0) // num_props
    min_glance_nll_loss = None
    words_mask1 = words_mask.unsqueeze(1) \
        .expand(bsz, num_props, -1).contiguous().view(bsz*num_props, -1)
    words_id1 = words_id.unsqueeze(1) \
        .expand(bsz, num_props, -1).contiguous().view(bsz*num_props, -1)

    nll_loss, acc = cal_nll_loss(words_logit, words_id1, words_mask1)
    nll_loss = nll_loss.view(bsz, num_props)
    min_nll_loss, best_idx = nll_loss.min(dim=-1)

    final_loss = min_nll_loss.mean()

    ref_nll_loss, ref_acc = cal_nll_loss(ref_words_logit, words_id, words_mask)
    final_loss = final_loss + ref_nll_loss.mean()
    final_loss = final_loss / 2

    if glance_words_logit is not None:
        glance_nll_loss, glance_acc = cal_nll_loss(glance_words_logit, words_id1, words_mask1)
        glance_nll_loss = glance_nll_loss.view(bsz, num_props)
        min_glance_nll_loss = glance_nll_loss.min(dim=-1)[0]
        final_loss = (final_loss * 2 + min_glance_nll_loss.mean()) / 3

    loss_dict = {
        'final_loss': final_loss.item(),
        'nll_loss': min_nll_loss.mean().item(),
    }
    loss_dict.update({
        'ref_nll_loss': ref_nll_loss.mean().item(),
    })

    if min_glance_nll_loss is not None:
        loss_dict.update(
            {'glance_nll_loss': min_glance_nll_loss.mean().item()}
        )

    return final_loss, loss_dict, best_idx


def glance_loss(words_logit, words_id, words_mask, gauss_left, gauss_right, glances, best_idx, num_props, **kwargs):
    B = best_idx.shape[0]
    N = num_props

    gauss_left = gauss_left.view(B, N)
    gauss_right = gauss_right.view(B, N)
    glances = glances.view(B, N)

    is_outside = (glances < gauss_left) | (glances > gauss_right)

    words_mask1 = words_mask.unsqueeze(1) \
        .expand(B, num_props, -1).contiguous().view(B*num_props, -1)
    words_id1 = words_id.unsqueeze(1) \
        .expand(B, num_props, -1).contiguous().view(B*num_props, -1)

    nll_loss, acc = cal_nll_loss(words_logit, words_id1, words_mask1)
    nll_loss = nll_loss.view(B, num_props)

    min_nll_loss, _ = nll_loss.min(dim=-1)

    pos_mask = F.one_hot(best_idx, num_classes=N).bool()
    real_neg_mask = is_outside & (~pos_mask)

    neg_counts = real_neg_mask.sum(dim=1)

    neg_loss_sum = (nll_loss * real_neg_mask.float()).sum(dim=1)

    neg_loss_mean = neg_loss_sum / (neg_counts + 1e-8)

    neg_nll_loss_1 = neg_loss_mean.clone()

    pos_is_bad = torch.gather(is_outside, 1, best_idx.unsqueeze(1)).squeeze(1)

    has_no_neg = (neg_counts == 0)

    if pos_is_bad.any():
        target_penalty = 1.0
        margin_val = kwargs.get("margin_2", 0.0)

        neg_nll_loss_1[pos_is_bad] = min_nll_loss[pos_is_bad] + margin_val - target_penalty

    condition_2 = has_no_neg & (~pos_is_bad)
    if condition_2.any():
        margin_val = kwargs.get("margin_2", 0.0)
        neg_nll_loss_1[condition_2] = min_nll_loss[condition_2] + margin_val + 0.1

    tmp_0 = torch.zeros_like(min_nll_loss)

    glance_loss = torch.max(min_nll_loss - neg_nll_loss_1 + kwargs["margin_2"], tmp_0)

    return glance_loss.mean(), {'glance_loss': glance_loss.mean().item()}


def glance_alignment_Loss(center, width, glances, best_idx, num_props, **kwargs):
    bsz = center.size(0) // num_props
    center = torch.gather(center.view(bsz, num_props), index=best_idx.unsqueeze(-1), dim=-1).squeeze(-1)
    width = torch.gather(width.view(bsz, num_props), index=best_idx.unsqueeze(-1), dim=-1).squeeze(-1)
    glances = glances.view(bsz, num_props)[:, 0]

    align_loss = (center - glances) ** 2 / (2 * (width ** 2 + 1e-4)) + 0.2 * torch.log(width + 1e-4)

    return align_loss.mean(), {"align_loss": align_loss.mean().item()}


def ivc_loss(words_logit, words_id, words_mask, num_props, neg_words_logit_1, neg_words_logit_2, ref_words_logit, **kwargs):
    bsz = words_logit.size(0) // num_props
    words_mask1 = words_mask.unsqueeze(1) \
        .expand(bsz, num_props, -1).contiguous().view(bsz*num_props, -1)
    words_id1 = words_id.unsqueeze(1) \
        .expand(bsz, num_props, -1).contiguous().view(bsz*num_props, -1)

    nll_loss, acc = cal_nll_loss(words_logit, words_id1, words_mask1)
    min_nll_loss, best_idx = nll_loss.view(bsz, num_props).min(dim=-1)

    ref_nll_loss, ref_acc = cal_nll_loss(ref_words_logit, words_id, words_mask)
    tmp_0 = torch.zeros_like(min_nll_loss)
    ref_loss = torch.max(min_nll_loss - ref_nll_loss + kwargs["margin_1"], tmp_0)
    rank_loss = ref_loss.mean()
    neg_nll_loss_1, neg_acc_1 = cal_nll_loss(neg_words_logit_1, words_id1, words_mask1)
    neg_nll_loss_1 = torch.gather(neg_nll_loss_1.view(bsz, num_props), index=best_idx.unsqueeze(-1), dim=-1).squeeze(-1)
    neg_loss_1 = torch.max(min_nll_loss - neg_nll_loss_1 + kwargs["margin_2"], tmp_0)
    rank_loss = rank_loss + neg_loss_1.mean()
    neg_nll_loss_2, neg_acc_2 = cal_nll_loss(neg_words_logit_2, words_id1, words_mask1)
    neg_nll_loss_2 = torch.gather(neg_nll_loss_2.view(bsz, num_props), index=best_idx.unsqueeze(-1), dim=-1).squeeze(-1)
    neg_loss_2 = torch.max(min_nll_loss - neg_nll_loss_2 + kwargs["margin_2"], tmp_0)
    rank_loss = rank_loss + neg_loss_2.mean()
    loss = kwargs['alpha_1'] * rank_loss

    gauss_weight = kwargs['gauss_weight'].view(bsz, num_props, -1)
    gauss_weight = gauss_weight / gauss_weight.sum(dim=-1, keepdim=True)
    target = torch.eye(num_props, device=gauss_weight.device).unsqueeze(0) * kwargs["lambda"]
    source = torch.matmul(gauss_weight, gauss_weight.transpose(1, 2))
    div_loss = torch.norm(target - source, dim=(1, 2))**2

    loss = loss + kwargs['alpha_2'] * div_loss.mean()

    return loss, {
        'ivc_loss': loss.item(),
        'neg_loss_1': neg_loss_1.mean().item(),
        'neg_loss_2': neg_loss_2.mean().item(),
        'ref_loss': ref_loss.mean().item(),
        'div_loss': div_loss.mean().item()
    }
