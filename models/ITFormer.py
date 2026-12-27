"""
ITFormer (Instruction-aware Time Series Transformer)

Stage-1 PS-Embedding extensions:
    1-A  PhysicsIdentityEmbedding  – learnable physical-identity vectors per channel
    1-B  TopologyVarBlock          – variable self-attention with SPD-based topology bias
Both modules can be enabled/disabled via args.use_physics_id / args.use_topology_bias
for ablation experiments.
"""
import math
import torch
import torch.nn.functional as F
from torch import nn
from timm.layers import Mlp, DropPath
from timm.layers.helpers import to_2tuple
from transformers.modeling_outputs import CausalLMOutputWithPast
from utils.position_coding import LearnablePositionalEmbedding, SinusoidalPositionalEncoding, RotaryPositionalEncoding
from models.layers.attention import InstructTimeAttention
from utils.log_util import adaptive_print

# ─────────────────────────────────────────────────────────────────────────────
# Original attention / block classes (unchanged)
# ─────────────────────────────────────────────────────────────────────────────

class SeqCrossAttention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_norm=False,
                 attn_drop=0., proj_drop=0., norm_layer=nn.LayerNorm):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim  = dim // num_heads
        self.scale     = self.head_dim ** -0.5
        self.q_proj    = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv_proj   = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.q_norm    = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm    = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj      = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, query, key_value, attn_mask=None):
        B, N, C = query.shape
        _, V, L, _ = key_value.shape
        key_value = key_value.view(B * V, L, C)
        q  = self.q_proj(query).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        kv = self.kv_proj(key_value).reshape(B * V, L, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv.unbind(0)
        k = k.view(B, V, self.num_heads, L, self.head_dim).permute(0, 2, 1, 3, 4).reshape(B * self.num_heads, V * L, self.head_dim)
        v = v.view(B, V, self.num_heads, L, self.head_dim).permute(0, 2, 1, 3, 4).reshape(B * self.num_heads, V * L, self.head_dim)
        q = self.q_norm(q).reshape(B * self.num_heads, N, self.head_dim)
        k = self.k_norm(k)
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask,
                                           dropout_p=self.attn_drop.p if self.training else 0.)
        x = x.view(B, self.num_heads, N, self.head_dim).permute(0, 2, 1, 3).reshape(B, N, C)
        return self.proj_drop(self.proj(x))


class SeqAttBlock(nn.Module):
    def __init__(self, dim, num_heads, qkv_bias=False, qk_norm=False,
                 proj_drop=0., attn_drop=0., init_values=None, drop_path=0.,
                 norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1    = norm_layer(dim)
        self.attn_seq = SeqCrossAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias,
                                          qk_norm=qk_norm, attn_drop=attn_drop,
                                          proj_drop=proj_drop, norm_layer=norm_layer)
        self.drop_path1 = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, key_value, attn_mask):
        x_input   = x
        x         = self.norm1(x)
        key_value = self.norm1(key_value)
        x = self.attn_seq(x, key_value, attn_mask)
        return x_input + self.drop_path1(x)


class VarCrossAttention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_norm=False,
                 attn_drop=0., proj_drop=0., norm_layer=nn.LayerNorm):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim  = dim // num_heads
        self.scale     = self.head_dim ** -0.5
        self.q_proj    = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv_proj   = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.q_norm    = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm    = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj      = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, query, key_value, attn_mask=None):
        B, N, C = query.shape
        _, V, L, _ = key_value.shape
        key_value = key_value.view(B * L, V, C)
        q  = self.q_proj(query).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        kv = self.kv_proj(key_value).reshape(B * L, V, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv.unbind(0)
        k = k.view(B, L, self.num_heads, V, self.head_dim).permute(0, 2, 1, 3, 4).reshape(B * self.num_heads, L * V, self.head_dim)
        v = v.view(B, L, self.num_heads, V, self.head_dim).permute(0, 2, 1, 3, 4).reshape(B * self.num_heads, L * V, self.head_dim)
        q = self.q_norm(q).reshape(B * self.num_heads, N, self.head_dim)
        k = self.k_norm(k)
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask,
                                           dropout_p=self.attn_drop.p if self.training else 0.)
        x = x.view(B, self.num_heads, N, self.head_dim).permute(0, 2, 1, 3).reshape(B, N, C)
        return self.proj_drop(self.proj(x))


class VarAttBlock(nn.Module):
    def __init__(self, dim, num_heads, qkv_bias=False, qk_norm=False,
                 proj_drop=0., attn_drop=0., init_values=None, drop_path=0.,
                 norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1    = norm_layer(dim)
        self.attn_var = VarCrossAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias,
                                          qk_norm=qk_norm, attn_drop=attn_drop,
                                          proj_drop=proj_drop, norm_layer=norm_layer)
        self.drop_path1 = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, key_value, attn_mask):
        x_input   = x
        x         = self.norm1(x)
        key_value = self.norm1(key_value)
        x = self.attn_var(x, key_value, attn_mask)
        return x_input + self.drop_path1(x)


class SeqAttention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_norm=False,
                 attn_drop=0., proj_drop=0., norm_layer=nn.LayerNorm):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim  = dim // num_heads
        self.scale     = self.head_dim ** -0.5
        self.qkv       = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm    = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm    = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj      = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, attn_mask=None):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask,
                                           dropout_p=self.attn_drop.p if self.training else 0.)
        x = x.transpose(1, 2).reshape(B, N, C)
        return self.proj_drop(self.proj(x))


class SelfAttBlock(nn.Module):
    def __init__(self, dim, num_heads, qkv_bias=False, qk_norm=False,
                 proj_drop=0., attn_drop=0., init_values=None, drop_path=0.,
                 norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1    = norm_layer(dim)
        self.attn_seq = SeqAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias,
                                     qk_norm=qk_norm, attn_drop=attn_drop,
                                     proj_drop=proj_drop, norm_layer=norm_layer)
        self.drop_path1 = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x, attn_mask=None):
        x_input = x
        x = self.norm1(x)
        x = self.attn_seq(x, attn_mask)
        return x_input + self.drop_path1(x)


class ITAttBlock(nn.Module):
    def __init__(self, dim, num_heads, qkv_bias=False, qk_norm=False,
                 proj_drop=0., attn_drop=0., init_values=None, drop_path=0.,
                 norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1   = norm_layer(dim)
        self.attn_it = InstructTimeAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias,
                                              qk_norm=qk_norm, attn_drop=attn_drop,
                                              proj_drop=proj_drop, norm_layer=norm_layer)
        self.drop_path1 = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x, memory, attn_mask=None):
        x_input = x
        x = self.attn_it(x, memory, attn_mask)
        return x_input + self.norm1(self.drop_path1(x))


class DecoderBasicBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, qkv_bias=False, qk_norm=False,
                 proj_drop=0., attn_drop=0., drop_path=0., act_layer=nn.GELU,
                 norm_layer=nn.LayerNorm, prefix_num=10):
        super().__init__()
        self.prefix_num = prefix_num
        self.self_attn  = SelfAttBlock(dim=dim, num_heads=num_heads, qkv_bias=qkv_bias,
                                        qk_norm=qk_norm, attn_drop=attn_drop,
                                        proj_drop=proj_drop, drop_path=drop_path,
                                        norm_layer=norm_layer)
        self.it_attn    = ITAttBlock(dim=dim, num_heads=num_heads, qkv_bias=qkv_bias,
                                      qk_norm=qk_norm, attn_drop=attn_drop,
                                      proj_drop=proj_drop, drop_path=drop_path,
                                      norm_layer=norm_layer)
        self.feed_forward_prefix = nn.Sequential(
            norm_layer(dim), nn.Linear(dim, int(dim * mlp_ratio)),
            act_layer(), nn.Dropout(proj_drop), nn.Linear(int(dim * mlp_ratio), dim))
        self.feed_forward_instruct = nn.Sequential(
            norm_layer(dim), nn.Linear(dim, int(dim * mlp_ratio)),
            act_layer(), nn.Dropout(proj_drop), nn.Linear(int(dim * mlp_ratio), dim))
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x, memory, attn_mask=None):
        x      = x + self.self_attn(x, attn_mask)
        prefix = x[:, :self.prefix_num, :]
        x      = self.feed_forward_instruct(x) + x
        prefix = prefix + self.it_attn(prefix, memory, attn_mask)
        prefix = prefix + self.feed_forward_prefix(prefix)
        return torch.cat([prefix, x[:, self.prefix_num:, :]], dim=1)


# ─────────────────────────────────────────────────────────────────────────────
# Stage-1 PS-Embedding  (Physical-Spatial Embedding)
#
# 1-A  PhysicsIdentityEmbedding
#       Encodes physical type and module for each of the 23 sensor channels.
#       Controlled by: args.use_physics_id  (default True)
#
# 1-B  TopologyVarBlock
#       Lightweight variable-level self-attention with learnable topology bias
#       B_structure initialized from the hydrogen-station SPD matrix.
#       Controlled by: args.use_topology_bias  (default True)
#
# Ablation-friendly: set use_physics_id=False / use_topology_bias=False to
# disable either component independently.
# ─────────────────────────────────────────────────────────────────────────────

class PhysicsIdentityEmbedding(nn.Module):
    """Stage 1-A: Physical Identity Embedding.

    Sensor channel label tables (index 0-22):
        0:vib  1:gas  2:flame  3:run_hours
        4:p_air_inst  5:p_oil_inj  6:p_in  7:p1  8:p2
        9:t_in_pre  10:t_in_post  11:t1_in  12:t1_out
        13:t2_in  14:t2_out  15:t_water_in  16:t_oil  17:t_heater
        18:p_N2  19:p_air_sys  20:tank_high  21:tank_mid  22:tank_low

    Physical types (5):
        0=pressure  1=temperature  2=vibration  3=concentration/safety  4=other
    Physical modules (6):
        0=storage_tank  1=compressor  2=heat_exchanger
        3=pipeline      4=valve       5=safety_sensor
    """
    # fmt: off
    _TYPE_IDS = [
        2,  #  0 vib         vibration
        3,  #  1 gas         concentration/safety
        3,  #  2 flame       concentration/safety
        4,  #  3 run_hours   other (operational)
        0,  #  4 p_air_inst  pressure
        0,  #  5 p_oil_inj   pressure
        0,  #  6 p_in        pressure
        0,  #  7 p1          pressure
        0,  #  8 p2          pressure
        1,  #  9 t_in_pre    temperature
        1,  # 10 t_in_post   temperature
        1,  # 11 t1_in       temperature
        1,  # 12 t1_out      temperature
        1,  # 13 t2_in       temperature
        1,  # 14 t2_out      temperature
        1,  # 15 t_water_in  temperature
        1,  # 16 t_oil       temperature
        1,  # 17 t_heater    temperature
        0,  # 18 p_N2        pressure
        0,  # 19 p_air_sys   pressure
        0,  # 20 tank_high   pressure
        0,  # 21 tank_mid    pressure
        0,  # 22 tank_low    pressure
    ]
    _MODULE_IDS = [
        1,  #  0 vib         compressor
        5,  #  1 gas         safety_sensor
        5,  #  2 flame       safety_sensor
        1,  #  3 run_hours   compressor
        3,  #  4 p_air_inst  pipeline (instrument air)
        1,  #  5 p_oil_inj   compressor
        1,  #  6 p_in        compressor
        1,  #  7 p1          compressor
        1,  #  8 p2          compressor
        2,  #  9 t_in_pre    heat_exchanger
        2,  # 10 t_in_post   heat_exchanger
        2,  # 11 t1_in       heat_exchanger
        2,  # 12 t1_out      heat_exchanger
        2,  # 13 t2_in       heat_exchanger
        2,  # 14 t2_out      heat_exchanger
        2,  # 15 t_water_in  heat_exchanger
        1,  # 16 t_oil       compressor (hydraulic)
        2,  # 17 t_heater    heat_exchanger
        0,  # 18 p_N2        storage_tank
        3,  # 19 p_air_sys   pipeline
        0,  # 20 tank_high   storage_tank
        0,  # 21 tank_mid    storage_tank
        0,  # 22 tank_low    storage_tank
    ]
    # fmt: on

    def __init__(self, num_vars: int, d_model: int):
        super().__init__()
        assert d_model % 2 == 0
        self.type_embed   = nn.Embedding(5, d_model // 2)
        self.module_embed = nn.Embedding(6, d_model // 2)
        self.proj = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU())
        nn.init.normal_(self.type_embed.weight,   std=0.02)
        nn.init.normal_(self.module_embed.weight, std=0.02)
        self.register_buffer('type_ids',
                             torch.tensor(self._TYPE_IDS[:num_vars],   dtype=torch.long))
        self.register_buffer('module_ids',
                             torch.tensor(self._MODULE_IDS[:num_vars], dtype=torch.long))

    def forward(self) -> torch.Tensor:
        """Returns physical-identity embedding matrix [num_vars, d_model]."""
        t_emb  = self.type_embed(self.type_ids)       # [V, d//2]
        m_emb  = self.module_embed(self.module_ids)   # [V, d//2]
        e_id   = torch.cat([t_emb, m_emb], dim=-1)   # [V, d]
        return self.proj(e_id)                         # [V, d]


class TopologyVarBlock(nn.Module):
    """Stage 1-B: Topology-aware variable interaction block.

    Performs lightweight multi-head self-attention over the variable dimension
    and injects a learnable topology bias B_structure [V, V] that is
    initialized from the SPD matrix of the hydrogen-station process graph:
        - sensors within `threshold` hops: bias = 0  (free attention)
        - sensors beyond `threshold` hops: bias = -1000 (soft suppression)

    Process topology (23-channel adjacency):
        intake (p_in) → stage-1 compression (p1) → stage-2 (p2) → storage tanks
        cooling loop: t_in → t1_in/out → t2_in/out  (heat exchangers)
        support: hydraulic oil, instrument air, nitrogen, safety sensors
    """
    # Undirected process-flow edges for 23 channels
    _EDGES = [
        # ── compressor operating-state coupling ──────────────────────
        (0, 1), (0, 2), (1, 2),   # vib/gas/flame tri-cluster (same area)
        (0, 3),                    # vib ↔ run_hours
        (0, 5), (0, 16), (3, 5),  # vib ↔ p_oil_inj, t_oil, run_hours↔p_oil_inj
        # ── instrument-air / hydraulic oil ────────────────────────────
        (4, 5), (4, 19), (5, 16),
        # ── main process chain: intake ────────────────────────────────
        (6, 9), (9, 10), (10, 17), (6, 7),
        # ── stage-1 compression ───────────────────────────────────────
        (0, 6), (0, 7),            # vib ↔ p_in, p1 (mechanical coupling)
        (10, 11), (7, 11), (11, 12),
        # ── stage-2 compression ───────────────────────────────────────
        (7, 8), (12, 13), (8, 13), (13, 14),
        # ── cooling water (heat exchanger) ────────────────────────────
        (15, 11), (15, 13),
        # ── outlet → storage tanks ────────────────────────────────────
        (14, 20), (8, 20),
        # ── storage-tank subsystem ────────────────────────────────────
        (18, 20), (19, 18), (20, 21), (21, 22),
        (3, 7),                    # run_hours ↔ p1 (overall compressor)
    ]

    def __init__(self, d_model: int, num_heads: int, num_vars: int,
                 threshold: int = 2):
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.head_dim  = d_model // num_heads
        self.scale     = self.head_dim ** -0.5
        self.norm      = nn.LayerNorm(d_model)
        self.q_proj    = nn.Linear(d_model, d_model, bias=True)
        self.k_proj    = nn.Linear(d_model, d_model, bias=True)
        self.v_proj    = nn.Linear(d_model, d_model, bias=True)
        self.out_proj  = nn.Linear(d_model, d_model, bias=True)
        # Learnable topology bias initialized from SPD matrix
        spd       = self._compute_spd(num_vars)
        init_bias = torch.where(spd <= threshold,
                                torch.zeros(num_vars, num_vars),
                                torch.full((num_vars, num_vars), -1000.0))
        self.B_structure = nn.Parameter(init_bias)

    def _compute_spd(self, num_vars: int) -> torch.Tensor:
        """BFS shortest-path distance matrix for the process-flow graph."""
        from collections import deque
        adj = {i: [] for i in range(num_vars)}
        for u, v in self._EDGES:
            if u < num_vars and v < num_vars:
                adj[u].append(v)
                adj[v].append(u)
        INF = float(num_vars)
        spd = torch.full((num_vars, num_vars), INF)
        for src in range(num_vars):
            spd[src, src] = 0
            queue = deque([src])
            while queue:
                node = queue.popleft()
                for nb in adj[node]:
                    if spd[src, nb] == INF:
                        spd[src, nb] = spd[src, node] + 1
                        queue.append(nb)
        return spd

    def forward(self, memory: torch.Tensor) -> torch.Tensor:
        """
        Args:
            memory: [B, V, P, D]  – variables × patches × dim
        Returns:
            [B, V, P, D]  (residual connection)
        """
        B, V, P, D = memory.shape
        H, hd = self.num_heads, self.head_dim
        # Time-average over patches → variable-level representation
        mem_avg  = memory.mean(dim=2)           # [B, V, D]
        mem_norm = self.norm(mem_avg)
        q = self.q_proj(mem_norm).view(B, V, H, hd).transpose(1, 2)  # [B,H,V,hd]
        k = self.k_proj(mem_norm).view(B, V, H, hd).transpose(1, 2)
        v = self.v_proj(mem_norm).view(B, V, H, hd).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) * self.scale               # [B,H,V,V]
        scores = scores + self.B_structure.unsqueeze(0).unsqueeze(0)   # topology bias
        scores = torch.softmax(scores, dim=-1)
        out = (scores @ v).transpose(1, 2).contiguous().view(B, V, D)  # [B,V,D]
        out = self.out_proj(out)
        # Broadcast back to [B, V, P, D] and add residual
        return memory + out.unsqueeze(2).expand(B, V, P, D)


# ─────────────────────────────────────────────────────────────────────────────
# ITFormer  (with integrated PS-Embedding)
# ─────────────────────────────────────────────────────────────────────────────

class ITFormer(nn.Module):
    def __init__(self, args):
        super(ITFormer, self).__init__()
        self.layers = nn.ModuleList([
            DecoderBasicBlock(
                dim=args.it_d_model, num_heads=args.it_n_heads, mlp_ratio=4.,
                qkv_bias=True, qk_norm=False,
                proj_drop=args.it_dropout, attn_drop=args.it_dropout,
                drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm,
                prefix_num=args.prefix_num
            ) for _ in range(args.it_layers)
        ])
        self.norm = nn.LayerNorm(args.it_d_model)

        # ── Original positional encodings ────────────────────────────
        self.time_pos    = SinusoidalPositionalEncoding(args.it_d_model)
        self.instruc_pos = SinusoidalPositionalEncoding(args.it_d_model)
        self.cycle_pos   = RotaryPositionalEncoding(args.it_d_model)

        self.prefix_num   = args.prefix_num
        self.prefix_token = nn.Parameter(torch.randn(1, args.prefix_num, args.it_d_model))

        # ── PS-Embedding modules (ablation-friendly) ─────────────────
        # Toggle via args.use_physics_id / args.use_topology_bias
        self.num_vars           = getattr(args, 'num_vars', 23)
        self.use_physics_id     = getattr(args, 'use_physics_id', True)
        self.use_topology_bias  = getattr(args, 'use_topology_bias', True)
        self.use_positional_encoding = getattr(args, 'use_positional_encoding', True)

        if self.use_physics_id:
            self.physics_id_embed = PhysicsIdentityEmbedding(
                num_vars=self.num_vars,
                d_model=args.it_d_model
            )

        if self.use_topology_bias:
            self.topology_var_block = TopologyVarBlock(
                d_model=args.it_d_model,
                num_heads=args.it_n_heads,
                num_vars=self.num_vars,
                threshold=getattr(args, 'topology_threshold', 2)
            )

    def forward(self, x, memory, stage=None, attn_mask=None):
        # ── Prefix token + instruction positional encoding ────────────
        x = torch.cat([self.prefix_token.repeat(x.shape[0], 1, 1), x], dim=1)
        x = x + self.instruc_pos(x)

        # ── Stage-aware temporal positional encoding on memory ────────
        if torch.is_tensor(stage):
            stage_list = stage.tolist()
        else:
            stage_list = stage

        cycle_index       = [i for i, s in enumerate(stage_list) if s not in (3, 4)]
        cross_cycle_idx   = [i for i, s in enumerate(stage_list) if s in (3, 4)]
        original_indices  = cycle_index + cross_cycle_idx
        reorder_map       = {idx: i for i, idx in enumerate(original_indices)}
        reverse_indices   = [reorder_map[i] for i in range(len(stage_list))]

        processed_memories = []
        if len(cycle_index) > 0:
            sub_memory = memory[cycle_index]
            b, V_dim, P_dim, d = sub_memory.shape
            sub_memory = sub_memory.view(b * V_dim, P_dim, d)
            if self.use_positional_encoding:
                sub_memory = sub_memory + self.time_pos(sub_memory)
            sub_memory = sub_memory.view(b, V_dim, P_dim, d)
            processed_memories.append((cycle_index, sub_memory))

        if len(cross_cycle_idx) > 0:
            sub_memory = memory[cross_cycle_idx]
            b, V_dim, P_dim, d = sub_memory.shape
            sub_memory = sub_memory.view(b * V_dim, P_dim, d)
            if self.use_positional_encoding:
                sub_memory = sub_memory + self.cycle_pos(sub_memory)
            sub_memory = sub_memory.view(b, V_dim, P_dim, d)
            processed_memories.append((cross_cycle_idx, sub_memory))

        if processed_memories:
            all_processed = torch.cat([m for _, m in processed_memories], dim=0)
            memory = all_processed[reverse_indices]

        # ── 1-A: Physical Identity Embedding ──────────────────────────
        if self.use_physics_id:
            E_id   = self.physics_id_embed()
            memory = memory + E_id[None, :, None, :]

        # ── 1-B: Topology Variable Attention ──────────────────────────
        if self.use_topology_bias:
            memory = self.topology_var_block(memory)

        # ── ITFormer Decoder Layers ───────────────────────────────────
        for layer in self.layers:
            x = layer(x, memory, attn_mask=attn_mask)

        x = self.norm(x)
        return x[:, :self.prefix_num, :]

def count_parameters(model):
    """统计模型中可训练参数的总数"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

if __name__ == "__main__":
    class Args:
        def __init__(self):
            self.it_d_model = 896
            self.it_n_heads = 16
            self.it_layers = 2
            self.it_dropout = 0.1
            self.prefix_num = 25
            self.num_vars = 23
            self.use_physics_id = True
            self.use_topology_bias = True
            self.topology_threshold = 2
            self.use_positional_encoding = True

    args = Args()
    model = ITFormer(args)
    total = count_parameters(model)
    print(f"Total trainable parameters: {total:,}")
