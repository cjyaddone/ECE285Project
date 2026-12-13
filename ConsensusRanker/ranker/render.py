"""Batched nvdiffrast rendering for test-time features (silhouette, depth, textured RGB).

Reuses the pilot camera convention (pilot/render.py: world Z-up, OpenGL w2c, perspective with fixed FOV) and adds an
image-plane affine (scale `a`, NDC shift `b`) applied in clip space, used to fit the 2D silhouette box to the input mask.
All images are returned in image convention (row 0 = top), matching PNGs on disk.
"""
import math

import numpy as np
import nvdiffrast.torch as dr
import torch

from pilot.render import _proj, _vertex_normals, make_camera

FOV = 40.0        # known input intrinsics (TRELLIS inputs in this benchmark: 40 deg FOV)
RADIUS = 2.5      # nominal camera distance; residual scale is absorbed by the 2D affine fit


def mvp_matrix(az, el, a=1.0, b=(0.0, 0.0), radius=RADIUS, fov=FOV):
    cam = make_camera(az, el, radius=radius, fov_deg=fov, res=1)
    A = np.array([[a, 0, 0, b[0]], [0, a, 0, b[1]], [0, 0, 1, 0], [0, 0, 0, 1.0]])
    return A @ _proj(fov) @ np.array(cam['w2c_opengl']), np.array(cam['w2c_opengl'])


class BatchRenderer:
    def __init__(self, device='cuda'):
        self.device = device
        self.ctx = dr.RasterizeCudaContext(device=device)

    def _prep(self, mesh):
        v = torch.as_tensor(mesh.verts, dtype=torch.float32, device=self.device)
        f = torch.as_tensor(mesh.faces, dtype=torch.int32, device=self.device)
        return v, f

    @torch.no_grad()
    def sil_depth(self, mesh, mvps, w2cs, res=128, chunk=96, want_depth=True):
        """mvps, w2cs: [B,4,4] numpy. Returns sil [B,res,res] (antialiased coverage), depth [B,res,res] (0 = empty)."""
        v, f = self._prep(mesh)
        vh = torch.cat([v, torch.ones_like(v[:, :1])], 1)
        sils, deps = [], []
        for s in range(0, len(mvps), chunk):
            M = torch.as_tensor(np.asarray(mvps[s:s + chunk]), dtype=torch.float32, device=self.device)
            clip = torch.einsum('nj,bij->bni', vh, M).contiguous()
            rast, _ = dr.rasterize(self.ctx, clip, f, (res, res))
            cov = (rast[..., 3:] > 0).float()
            sil = dr.antialias(cov, rast, clip, f)[..., 0]
            sils.append(torch.flip(sil, dims=[1]))
            if want_depth:
                W = torch.as_tensor(np.asarray(w2cs[s:s + chunk]), dtype=torch.float32, device=self.device)
                zc = -torch.einsum('nj,bj->bn', vh, W[:, 2])[..., None].contiguous()   # distance along view axis
                d, _ = dr.interpolate(zc, rast, f)
                deps.append(torch.flip(d[..., 0] * cov[..., 0], dims=[1]))
        sil = torch.cat(sils)
        return sil, (torch.cat(deps) if want_depth else None)

    @torch.no_grad()
    def rgb(self, mesh, mvp, c2w, res=512, ambient=0.45):
        """Textured two-sided Lambert render, same shading as pilot/render.py. Returns rgb (white bg) and alpha, numpy."""
        v, f = self._prep(mesh)
        M = torch.as_tensor(mvp, dtype=torch.float32, device=self.device)
        clip = (torch.cat([v, torch.ones_like(v[:, :1])], 1) @ M.T)[None].contiguous()
        rast, _ = dr.rasterize(self.ctx, clip, f, (res, res))
        if mesh.uv is not None and mesh.texture is not None:
            uv = torch.as_tensor(mesh.uv, dtype=torch.float32, device=self.device)[None]
            tex = torch.as_tensor(np.ascontiguousarray(mesh.texture[::-1]), dtype=torch.float32, device=self.device)[None]
            uvi, _ = dr.interpolate(uv, rast, f)
            albedo = dr.texture(tex, uvi, filter_mode='linear')
        else:
            albedo = torch.full((1, res, res, 3), 0.7, device=self.device)
        n, _ = dr.interpolate(_vertex_normals(v, f.long())[None], rast, f)
        n = torch.nn.functional.normalize(n, dim=-1)
        light = torch.as_tensor(c2w[:3, 2] + 0.5 * c2w[:3, 1], dtype=torch.float32, device=self.device)
        light = light / light.norm()
        shade = ambient + (1 - ambient) * (n @ light).abs()[..., None]
        alpha = (rast[..., 3:] > 0).float()
        rgb = (albedo * shade).clamp(0, 1) * alpha + (1 - alpha)
        out = dr.antialias(torch.cat([rgb, alpha], -1).contiguous(), rast, clip, f)[0]
        out = torch.flip(out, dims=[0])
        return out[..., :3].cpu().numpy(), out[..., 3].cpu().numpy()


def mask_bbox(m, thr=0.5):
    """m: [..., H, W] torch. Returns (cx, cy, size) in NDC (+y up); size = max(width, height) in NDC units."""
    H, W = m.shape[-2:]
    on = m > thr
    rows, cols = on.any(-1), on.any(-2)
    ar_r = torch.arange(H, device=m.device).float()
    ar_c = torch.arange(W, device=m.device).float()
    big = 1e9
    r0 = torch.where(rows, ar_r, big).amin(-1); r1 = torch.where(rows, ar_r, -big).amax(-1)
    c0 = torch.where(cols, ar_c, big).amin(-1); c1 = torch.where(cols, ar_c, -big).amax(-1)
    cx = ((c0 + c1 + 1) / 2) / W * 2 - 1
    cy = 1 - ((r0 + r1 + 1) / 2) / H * 2
    size = torch.maximum((c1 - c0 + 1) / W, (r1 - r0 + 1) / H) * 2
    return cx, cy, size


def soft_iou(a, b, thr=0.5):
    a, b = a > thr, b > thr
    inter = (a & b).flatten(-2).sum(-1).float()
    union = (a | b).flatten(-2).sum(-1).float()
    return torch.where(union > 0, inter / union.clamp(min=1), torch.ones_like(union))
