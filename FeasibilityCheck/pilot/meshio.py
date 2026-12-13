"""Mesh loading (GSO OBJ, TRELLIS GLB), normalization and surface sampling. All meshes are Z-up."""
import os

import numpy as np
import torch
import trimesh
from PIL import Image

# TRELLIS to_glb rotates z-up -> y-up with v_glb = v @ GLB_ROT; undo with v @ GLB_ROT.T
GLB_ROT = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)


class TexMesh:
    """Minimal textured mesh: per-vertex uv (OBJ convention, v up), texture as HxWx3 float in [0,1]."""

    def __init__(self, verts, faces, uv=None, texture=None, vcolor=None):
        self.verts = np.asarray(verts, dtype=np.float64)
        self.faces = np.asarray(faces, dtype=np.int64)
        self.uv = None if uv is None else np.asarray(uv, dtype=np.float32)
        self.texture = texture
        self.vcolor = vcolor

    def transformed(self, M):
        """Apply a 4x4 (similarity) transform to the vertices."""
        v = self.verts @ M[:3, :3].T + M[:3, 3]
        return TexMesh(v, self.faces, self.uv, self.texture, self.vcolor)


def _texture_from_visual(visual):
    mat = getattr(visual, 'material', None)
    img = None
    if mat is not None:
        img = getattr(mat, 'baseColorTexture', None) or getattr(mat, 'image', None)
    if img is None:
        return None
    return np.asarray(img.convert('RGB'), dtype=np.float32) / 255.0


def _from_trimesh(m):
    uv = getattr(m.visual, 'uv', None)
    tex = _texture_from_visual(m.visual) if uv is not None else None
    vcolor = None
    if tex is None and m.visual.kind == 'vertex':
        vcolor = np.asarray(m.visual.vertex_colors[:, :3], dtype=np.float32) / 255.0
    return TexMesh(m.vertices, m.faces, uv, tex, vcolor)


def load_gso(gso_obj_dir):
    m = trimesh.load(os.path.join(gso_obj_dir, 'meshes', 'model.obj'), process=False, force='mesh')
    mesh = _from_trimesh(m)
    tex_path = os.path.join(gso_obj_dir, 'materials', 'textures', 'texture.png')
    if mesh.texture is None and os.path.exists(tex_path):  # GSO .mtl points at meshes/texture.png, which is absent
        mesh.texture = np.asarray(Image.open(tex_path).convert('RGB'), dtype=np.float32) / 255.0
    return mesh


def load_trellis_glb(path):
    m = trimesh.load(path, process=False, force='mesh')
    mesh = _from_trimesh(m)
    mesh.verts = mesh.verts @ GLB_ROT.T
    return mesh


def normalize_unit_box(verts):
    """Center the axis-aligned bounding box at the origin and scale its longest side to 1."""
    lo, hi = verts.min(0), verts.max(0)
    center = (lo + hi) / 2
    scale = 1.0 / (hi - lo).max()
    M = np.eye(4)
    M[:3, :3] *= scale
    M[:3, 3] = -center * scale
    return M


def save_npz(mesh, path):
    np.savez_compressed(path, verts=mesh.verts, faces=mesh.faces,
                        uv=mesh.uv if mesh.uv is not None else np.zeros((0, 2)))
    if mesh.texture is not None:
        Image.fromarray((mesh.texture * 255).astype(np.uint8)).save(os.path.splitext(path)[0] + '_texture.png')


def load_npz(path):
    d = np.load(path)
    tex_path = os.path.splitext(path)[0] + '_texture.png'
    tex = np.asarray(Image.open(tex_path).convert('RGB'), dtype=np.float32) / 255.0 if os.path.exists(tex_path) else None
    uv = d['uv'] if len(d['uv']) else None
    return TexMesh(d['verts'], d['faces'], uv, tex)


def sample_surface(verts, faces, n, seed=0, device='cuda'):
    """Area-weighted uniform surface samples, returned as a float32 torch tensor [n, 3]."""
    g = torch.Generator(device=device).manual_seed(seed)
    v = torch.as_tensor(verts, dtype=torch.float32, device=device)
    f = torch.as_tensor(faces, dtype=torch.long, device=device)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    area = torch.linalg.cross(b - a, c - a).norm(dim=1)
    idx = torch.multinomial(area / area.sum(), n, replacement=True, generator=g)
    r1 = torch.rand(n, 1, device=device, generator=g).sqrt()
    r2 = torch.rand(n, 1, device=device, generator=g)
    return (1 - r1) * a[idx] + r1 * (1 - r2) * b[idx] + r1 * r2 * c[idx]
