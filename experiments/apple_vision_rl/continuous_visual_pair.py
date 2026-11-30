"""Make the native flow sensitive to distinct views at matched measured arm states."""

import numpy as np
import torch
import torch.nn.functional as F

from .continuous_chunk import ACTION_DIM, HORIZON, normalize_actions


MAX_POSITION_DIFFERENCE_M = .012
MAX_ORIENTATION_DIFFERENCE_RAD = .075
MAX_JAW_DIFFERENCE_M = .0007
MIN_TEACHER_CONTRAST_M = .018
PREFIXES = (4,8,HORIZON)


def candidate_pairs(first, second, maximum=32):
    """Use actual synchronized teacher chunks with different destinations, not edited images."""
    ranked = []
    for a in first:
        for b in second:
            qa, qb = a.measured, b.measured
            position = float(np.linalg.norm(qa[:3]-qb[:3]))
            rotation = 2.*float(np.arccos(np.clip(abs(qa[3:7]@qb[3:7]),0.,1.)))
            gap = abs(qa[7]-qb[7])
            if (position > MAX_POSITION_DIFFERENCE_M or rotation > MAX_ORIENTATION_DIFFERENCE_RAD
                    or gap > MAX_JAW_DIFFERENCE_M):
                continue
            contrasts = np.cumsum(a.actions[:,:3]-b.actions[:,:3],axis=0)[np.array(PREFIXES)-1]
            strength = float(np.max(np.linalg.norm(contrasts,axis=1)))
            if strength >= MIN_TEACHER_CONTRAST_M:
                ranked.append((position+.07*rotation-.24*strength, a.stamp_ns, b.stamp_ns, a, b))
    picked, used_a, used_b = [],set(),set()
    for _, ta, tb, a, b in sorted(ranked,key=lambda row:row[:3]):
        if ta in used_a or tb in used_b:
            continue
        used_a.add(ta)
        used_b.add(tb)
        picked.append((a,b))
        if len(picked) >= maximum:
            break
    return picked


def directional_contrast(velocity, teacher):
    if (teacher.shape != velocity.shape or teacher.ndim != 3 or teacher.shape[0] == 0
            or teacher.shape[0] % 2 or teacher.shape[1:] != (HORIZON,ACTION_DIM)):
        raise ValueError("Use alternating paired 16 by 7 native velocity and teacher chunks")
    idx = [n-1 for n in PREFIXES]
    # At t=1 the paired activations see identical noise: x0=z-v, so clean differences equal negative velocity differences.
    predicted = torch.cumsum(velocity[1::2,:,:3]-velocity[::2,:,:3],dim=1)[:,idx]
    desired = torch.cumsum(teacher[::2,:,:3]-teacher[1::2,:,:3],dim=1)[:,idx]
    return F.huber_loss(predicted,desired,delta=.20)


def losses(model, images, states, instructions, teacher):
    from .continuous_smolvla import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    if len(images) < 2 or len(images)%2:
        raise ValueError("Two independent views are required in each matched pair")
    data = model.batch(images,states,instructions)
    data[ACTION] = torch.from_numpy(normalize_actions(teacher)).to(model.actor.device)
    policy, core = model.policy, model.policy.model
    actions = policy.prepare_action(data)
    noise = core.sample_noise(actions[::2].shape,actions.device).repeat_interleave(2,dim=0)
    schedule = torch.ones(len(images),device=actions.device)
    saved = []
    hook = core.action_out_proj.register_forward_hook(lambda _module,_inputs,value:saved.append(value))
    try:
        with model.actor.autocast():
            pixels,mask = policy.prepare_images(data)
            error = core(pixels,mask,data[OBS_LANGUAGE_TOKENS],data[OBS_LANGUAGE_ATTENTION_MASK],
                         policy.prepare_state(data),actions,noise=noise,time=schedule)
    finally:
        hook.remove()
    if len(saved) != 1 or saved[0].shape != actions.shape or error.shape != actions.shape:
        raise RuntimeError("The pinned flow model changed its native velocity interface")
    dims = slice(0,ACTION_DIM)
    return error[...,dims].float().mean(), directional_contrast(saved[0][...,dims].float(),actions[...,dims])
