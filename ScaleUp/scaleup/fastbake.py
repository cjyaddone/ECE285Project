"""Throughput-optimised drop-in for trellis.utils.postprocessing_utils.bake_texture(mode='opt').

Same optimisation problem, same view sampling (global np.random), same Adam/cosine schedule, same TV loss.
Differences are purely mechanical:
  * the masked observation pixels are gathered once per view (no per-step boolean indexing => no host sync),
  * uv / uv_dr are cropped to the mask bounding box (dr.texture is per-pixel, so masked values are identical),
  * no loss.item() per step (the original calls it even when verbose=False => a device sync every step).
Results match the original up to float atomics nondeterminism in the texture backward pass (see tests).
"""
import numpy as np
import torch
import cv2
import nvdiffrast.torch as dr
import utils3d


def bake_texture_fast(vertices, faces, uvs, observations, masks, extrinsics, intrinsics, texture_size=2048,
                      near=0.1, far=10.0, mode='opt', lambda_tv=1e-2, verbose=False):
    assert mode == 'opt'
    vertices = torch.tensor(vertices).cuda()
    faces = torch.tensor(faces.astype(np.int32)).cuda()
    uvs = torch.tensor(uvs).cuda()
    views = [utils3d.torch.extrinsics_to_view(torch.tensor(e).cuda()) for e in extrinsics]
    projections = [utils3d.torch.intrinsics_to_perspective(torch.tensor(i).cuda(), near, far) for i in intrinsics]
    rastctx = utils3d.torch.RastContext(backend='cuda')
    per_view = []
    for obs, m, view, proj in zip(observations, masks, views, projections):
        H, W = obs.shape[:2]
        with torch.no_grad():
            rast = utils3d.torch.rasterize_triangle_faces(rastctx, vertices[None], faces, W, H, uv=uvs[None],
                                                          view=view, projection=proj)
        mf = np.ascontiguousarray(m[::-1])                    # original flips obs & mask vertically
        ys, xs = np.nonzero(mf)
        if len(ys) == 0:
            per_view.append(None); continue
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        sub = mf[y0:y1, x0:x1]
        idx = torch.from_numpy(np.flatnonzero(sub)).cuda()
        o = torch.tensor(obs / 255.0).float().cuda().flip(0)[y0:y1, x0:x1].reshape(-1, 3).index_select(0, idx)
        uv = rast['uv'][:, y0:y1, x0:x1].contiguous()
        uv_dr = rast['uv_dr'][:, y0:y1, x0:x1].contiguous()
        per_view.append((uv, uv_dr, o, idx))
        del rast

    texture = torch.nn.Parameter(torch.zeros((1, texture_size, texture_size, 3), dtype=torch.float32).cuda())
    optimizer = torch.optim.Adam([texture], betas=(0.5, 0.9), lr=1e-2)
    total_steps = 2500
    for step in range(total_steps):
        optimizer.zero_grad()
        selected = np.random.randint(0, len(views))
        pv = per_view[selected]
        loss = 0.0
        if pv is not None:
            uv, uv_dr, o, idx = pv
            render = dr.texture(texture, uv, uv_dr)[0].reshape(-1, 3).index_select(0, idx)
            loss = torch.nn.functional.l1_loss(render, o)
        if lambda_tv > 0:
            loss = loss + lambda_tv * (torch.nn.functional.l1_loss(texture[:, :-1], texture[:, 1:]) +
                                       torch.nn.functional.l1_loss(texture[:, :, :-1], texture[:, :, 1:]))
        loss.backward()
        optimizer.step()
        optimizer.param_groups[0]['lr'] = 1e-5 + 0.5 * (1e-2 - 1e-5) * (1 + np.cos(np.pi * step / total_steps))
    texture = np.clip(texture[0].flip(0).detach().cpu().numpy() * 255, 0, 255).astype(np.uint8)
    mask = 1 - utils3d.torch.rasterize_triangle_faces(rastctx, (uvs * 2 - 1)[None], faces, texture_size,
                                                      texture_size)['mask'][0].detach().cpu().numpy().astype(np.uint8)
    return cv2.inpaint(texture, mask, 3, cv2.INPAINT_TELEA)


def install():
    """Monkeypatch TRELLIS so postprocessing_utils.to_glb uses the fast baker."""
    from trellis.utils import postprocessing_utils as pu
    pu.bake_texture = bake_texture_fast
