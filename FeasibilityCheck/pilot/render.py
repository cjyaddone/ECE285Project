"""Cameras and an nvdiffrast mesh renderer shared by GT and generated meshes (identical shading for both).

Camera convention: world is Z-up. Camera on a sphere at (azimuth, elevation, radius) looking at the origin.
`w2c` is an OpenGL-style world-to-camera matrix (camera looks down -z, +y up); `K` is OpenCV-style pixel intrinsics.
"""
import math

import numpy as np
import nvdiffrast.torch as dr
import torch


def make_camera(az_deg, el_deg, radius=2.5, fov_deg=40.0, res=512):
    az, el = math.radians(az_deg), math.radians(el_deg)
    eye = radius * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    fwd = -eye / np.linalg.norm(eye)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    c2w = np.eye(4)
    c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = right, up, -fwd, eye
    f = 0.5 * res / math.tan(math.radians(fov_deg) / 2)
    return {'azimuth_deg': az_deg, 'elevation_deg': el_deg, 'radius': radius, 'fov_deg': fov_deg, 'resolution': res,
            'c2w_opengl': c2w.tolist(), 'w2c_opengl': np.linalg.inv(c2w).tolist(),
            'K': [[f, 0, res / 2], [0, f, res / 2], [0, 0, 1]]}


def _proj(fov_deg, near=0.1, far=20.0):
    t = 1.0 / math.tan(math.radians(fov_deg) / 2)
    return np.array([[t, 0, 0, 0], [0, t, 0, 0],
                     [0, 0, -(far + near) / (far - near), -2 * far * near / (far - near)], [0, 0, -1, 0]])


def _vertex_normals(v, f):
    fn = torch.linalg.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    vn = torch.zeros_like(v).index_add_(0, f[:, 0], fn).index_add_(0, f[:, 1], fn).index_add_(0, f[:, 2], fn)
    return torch.nn.functional.normalize(vn, dim=1)


class Renderer:
    def __init__(self, device='cuda'):
        self.device = device
        self.ctx = dr.RasterizeCudaContext(device=device)

    @torch.no_grad()
    def render(self, mesh, cam, ambient=0.45, bg=1.0):
        """Returns (rgb [H,W,3] composited on `bg`, alpha [H,W]) as float32 numpy, values in [0,1]."""
        dev, res = self.device, cam['resolution']
        v = torch.as_tensor(mesh.verts, dtype=torch.float32, device=dev)
        f = torch.as_tensor(mesh.faces, dtype=torch.int32, device=dev)
        mvp = torch.as_tensor(_proj(cam['fov_deg']) @ np.array(cam['w2c_opengl']), dtype=torch.float32, device=dev)
        clip = (torch.cat([v, torch.ones_like(v[:, :1])], 1) @ mvp.T)[None]
        rast, _ = dr.rasterize(self.ctx, clip, f, (res, res))
        # albedo
        if mesh.uv is not None and mesh.texture is not None:
            uv = torch.as_tensor(mesh.uv, dtype=torch.float32, device=dev)[None]
            tex = torch.as_tensor(np.ascontiguousarray(mesh.texture[::-1]), dtype=torch.float32, device=dev)[None]
            uvi, _ = dr.interpolate(uv, rast, f)
            albedo = dr.texture(tex, uvi, filter_mode='linear')
        elif mesh.vcolor is not None:
            albedo, _ = dr.interpolate(torch.as_tensor(mesh.vcolor, device=dev)[None], rast, f)
        else:
            albedo = torch.full((1, res, res, 3), 0.7, device=dev)
        # two-sided Lambert, light attached to the camera (slightly above it)
        n, _ = dr.interpolate(_vertex_normals(v, f.long())[None], rast, f)
        n = torch.nn.functional.normalize(n, dim=-1)
        c2w = np.array(cam['c2w_opengl'])
        light = torch.as_tensor(c2w[:3, 2] + 0.5 * c2w[:3, 1], dtype=torch.float32, device=dev)
        light = light / light.norm()
        shade = ambient + (1 - ambient) * (n @ light).abs()[..., None]
        alpha = (rast[..., 3:] > 0).float()
        rgb = (albedo * shade).clamp(0, 1) * alpha + bg * (1 - alpha)
        out = dr.antialias(torch.cat([rgb, alpha], -1).contiguous(), rast, clip, f)[0]
        out = torch.flip(out, dims=[0])  # nvdiffrast rows go bottom-up
        return out[..., :3].cpu().numpy(), out[..., 3].cpu().numpy()
