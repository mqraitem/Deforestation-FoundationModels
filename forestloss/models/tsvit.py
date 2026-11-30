import torch
from torch import einsum, nn
import torch.nn.functional as F
from einops import rearrange, repeat
from einops.layers.torch import Rearrange


# Adapted from the dense TSViT segmentation implementation in DeepSatModels:
# https://github.com/michaeltrs/DeepSatModels/blob/main/models/TSViT/TSViTdense.py
# https://github.com/michaeltrs/DeepSatModels/blob/main/models/TSViT/module.py


class PreNorm(nn.Module):
	def __init__(self, dim, fn):
		super().__init__()
		self.norm = nn.LayerNorm(dim)
		self.fn = fn

	def forward(self, x, **kwargs):
		return self.fn(self.norm(x), **kwargs)


class FeedForward(nn.Module):
	def __init__(self, dim, hidden_dim, dropout=0.0):
		super().__init__()
		self.net = nn.Sequential(
			nn.Linear(dim, hidden_dim),
			nn.GELU(),
			nn.Dropout(dropout),
			nn.Linear(hidden_dim, dim),
			nn.Dropout(dropout),
		)

	def forward(self, x):
		return self.net(x)


class Attention(nn.Module):
	def __init__(self, dim, heads=8, dim_head=64, dropout=0.0):
		super().__init__()
		inner_dim = dim_head * heads
		project_out = not (heads == 1 and dim_head == dim)

		self.heads = heads
		self.scale = dim_head ** -0.5
		self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
		self.to_out = (
			nn.Sequential(
				nn.Linear(inner_dim, dim),
				nn.Dropout(dropout),
			)
			if project_out
			else nn.Identity()
		)

	def forward(self, x):
		b, n, _, h = *x.shape, self.heads
		qkv = self.to_qkv(x).chunk(3, dim=-1)
		q, k, v = map(lambda t: rearrange(t, "b n (h d) -> b h n d", h=h), qkv)
		dots = einsum("b h i d, b h j d -> b h i j", q, k) * self.scale
		attn = dots.softmax(dim=-1)
		out = einsum("b h i j, b h j d -> b h i d", attn, v)
		out = rearrange(out, "b h n d -> b n (h d)")
		return self.to_out(out)


class Transformer(nn.Module):
	def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0.0):
		super().__init__()
		self.layers = nn.ModuleList([])
		for _ in range(depth):
			self.layers.append(
				nn.ModuleList(
					[
						PreNorm(dim, Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)),
						PreNorm(dim, FeedForward(dim, mlp_dim, dropout=dropout)),
					]
				)
			)
		self.norm = nn.LayerNorm(dim)

	def forward(self, x):
		for attn, ff in self.layers:
			x = attn(x) + x
			x = ff(x) + x
		return self.norm(x)


class TSViT(nn.Module):
	"""Temporal-Spatial ViT dense segmentation model for NRT HLS tensors.

	The original DeepSatModels TSViT expects a day-of-year feature channel and
	projects it through a temporal embedding. This port receives day-of-year from
	the NRT dataloader metadata and keeps the same factorized temporal-then-
	spatial attention layout.
	"""

	def __init__(
		self,
		in_channels=6,
		n_classes=2,
		image_size=224,
		patch_size=16,
		num_frames=4,
		dim=128,
		temporal_depth=4,
		spatial_depth=2,
		heads=4,
		dim_head=32,
		scale_dim=4,
		dropout=0.0,
		emb_dropout=0.0,
	):
		super().__init__()
		self.uses_nrt_dates = True
		if image_size % patch_size != 0:
			raise ValueError(f"image_size ({image_size}) must be divisible by patch_size ({patch_size})")

		self.image_size = image_size
		self.patch_size = patch_size
		self.num_patches_1d = image_size // patch_size
		self.num_patches = self.num_patches_1d ** 2
		self.num_classes = n_classes
		self.num_frames = num_frames
		self.dim = dim

		patch_dim = in_channels * patch_size ** 2
		self.to_patch_embedding = nn.Sequential(
			Rearrange("b t c (h p1) (w p2) -> (b h w) t (p1 p2 c)", p1=patch_size, p2=patch_size),
			nn.Linear(patch_dim, dim),
		)
		self.to_temporal_embedding_input = nn.Linear(366, dim)
		self.temporal_token = nn.Parameter(torch.randn(1, n_classes, dim))
		self.temporal_transformer = Transformer(
			dim,
			temporal_depth,
			heads,
			dim_head,
			dim * scale_dim,
			dropout,
		)
		self.space_pos_embedding = nn.Parameter(torch.randn(1, self.num_patches, dim))
		self.space_transformer = Transformer(
			dim,
			spatial_depth,
			heads,
			dim_head,
			dim * scale_dim,
			dropout,
		)
		self.dropout = nn.Dropout(emb_dropout)
		self.mlp_head = nn.Sequential(
			nn.LayerNorm(dim),
			nn.Linear(dim, patch_size ** 2),
		)

	def _temporal_embedding(self, b, t, device, doys=None):
		if doys is None:
			raise ValueError("TSViT requires day-of-year metadata (`doys`) with shape (B, T).")
		doys = doys.to(device=device, dtype=torch.long)
		if doys.ndim != 2:
			raise ValueError(f"Expected doys shape (B, T), got {tuple(doys.shape)}")
		if doys.shape[0] != b or doys.shape[1] != t:
			raise ValueError(f"Expected doys shape ({b}, {t}), got {tuple(doys.shape)}")
		doy_idx = torch.clamp(doys - 1, min=0, max=365)
		doy_one_hot = F.one_hot(doy_idx, num_classes=366).to(torch.float32)
		return self.to_temporal_embedding_input(doy_one_hot.reshape(-1, 366)).reshape(b, t, self.dim)

	def forward(self, x, years=None, months=None, doys=None, location_coords=None):
		if x.ndim != 5:
			raise ValueError(f"TSViT expects input shape (B, C, T, H, W), got {tuple(x.shape)}")

		b, c, t, h, w = x.shape
		if t != self.num_frames:
			raise ValueError(f"Expected {self.num_frames} temporal frames, got {t}")
		if h != self.image_size or w != self.image_size:
			raise ValueError(f"Expected spatial size {self.image_size}x{self.image_size}, got {h}x{w}")

		x = x.permute(0, 2, 1, 3, 4)
		x = self.to_patch_embedding(x)
		x = x.reshape(b, self.num_patches, t, self.dim)
		x = x + self._temporal_embedding(b, t, x.device, doys=doys).unsqueeze(1)
		x = x.reshape(b * self.num_patches, t, self.dim)

		cls_temporal_tokens = repeat(
			self.temporal_token,
			"() n d -> b n d",
			b=b * self.num_patches,
		)
		x = torch.cat((cls_temporal_tokens, x), dim=1)
		x = self.temporal_transformer(x)
		x = x[:, :self.num_classes]

		x = x.reshape(b, self.num_patches, self.num_classes, self.dim)
		x = x.permute(0, 2, 1, 3).reshape(b * self.num_classes, self.num_patches, self.dim)
		x = x + self.space_pos_embedding
		x = self.dropout(x)
		x = self.space_transformer(x)
		x = self.mlp_head(x.reshape(-1, self.dim))
		x = x.reshape(b, self.num_classes, self.num_patches, self.patch_size ** 2)
		return rearrange(
			x,
			"b c (h1 w1) (p1 p2) -> b c (h1 p1) (w1 p2)",
			h1=self.num_patches_1d,
			w1=self.num_patches_1d,
			p1=self.patch_size,
			p2=self.patch_size,
		)
