"""
QGTE: Question-Guided Temporal Extraction

替代 ITFormer 中的 LIT+ITA 两阶段问题引导机制。

设计思路（参考 BLIP-2 Q-Former，保留完整问题信息）：
    Q            = Q_learn                                    ∈ R^{m×d}
    Q_conditioned = CrossAttn(Q, K=H_q, V=H_q)               ∈ R^{m×d}
    H_fusion     = CrossAttn(Q_conditioned, K=H_sem, V=H_sem) ∈ R^{m×d}

其中：
    H_q     : LLM Embedder 输出的问题表示，shape [B, N, d]（保留所有 token 信息）
    H_sem   : TS Encoder 输出（经 ts_project 投影后），shape [B, V, L, d]
    Q_learn : 可学习查询 token，shape [m, d]，m = prefix_num
    m       : 超参数（prefix_num，默认 25）

与 ITFormer LIT+ITA 的对比：
    ITFormer : LIT 多步生成指令 token I* + ITA Channel-level/Time-level 两阶段交叉注意力
    QGTE     : 两阶段交叉注意力（Q→H_q，再→H_sem），保留完整问题信息

核心改进：
    - 不对问题表示 H_q 进行 MeanPool，而是让 Q_learn 通过交叉注意力与完整问题交互
    - 第一阶段 CrossAttn 充分提取问题信息到 Q_learn
    - 第二阶段 CrossAttn 在有问题引导的基础上提取时序信息
    - 保留 PS-Embedding（PhysicsIdentityEmbedding + TopologyVarBlock）和位置编码
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import DropPath

from models.ITFormer import (
    PhysicsIdentityEmbedding,
    TopologyVarBlock,
)
from utils.position_coding import (
    LearnablePositionalEmbedding,
    SinusoidalPositionalEncoding,
    RotaryPositionalEncoding,
)


class QGTECrossAttention(nn.Module):
    """单层多头交叉注意力：Q 来自问题条件化查询，K/V 来自时序表示。"""

    def __init__(self, d_model: int, num_heads: int,
                 attn_drop: float = 0., proj_drop: float = 0.,
                 norm_layer=nn.LayerNorm):
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.head_dim  = d_model // num_heads
        self.scale     = self.head_dim ** -0.5

        self.q_proj  = nn.Linear(d_model, d_model, bias=True)
        self.k_proj  = nn.Linear(d_model, d_model, bias=True)
        self.v_proj  = nn.Linear(d_model, d_model, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=True)

        self.q_norm = norm_layer(self.head_dim)
        self.k_norm = norm_layer(self.head_dim)

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, query: torch.Tensor, key_value: torch.Tensor) -> torch.Tensor:
        """
        Args:
            query    : [B, m, d]   — 问题条件化可学习查询
            key_value: [B, S, d]   — 展平后的时序表示（S = V*L）
        Returns:
            [B, m, d]
        """
        B, m, d = query.shape
        S = key_value.shape[1]

        q = self.q_proj(query).reshape(B, m, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key_value).reshape(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(key_value).reshape(B, S, self.num_heads, self.head_dim).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)

        out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.attn_drop.p if self.training else 0.
        )  # [B, num_heads, m, head_dim]

        out = out.transpose(1, 2).reshape(B, m, d)
        return self.proj_drop(self.out_proj(out))


class QGTEFormer(nn.Module):
    """
    Question-Guided Temporal Extraction (QGTE) 模块。

    替代 ITFormer，作为 TLM 中的时序-语言对齐桥接器。
    接口与 ITFormer 完全兼容（输入/输出 shape 相同），
    但不需要 stage 参数（问题条件已提供语义引导）。

    Args:
        args: 与 ITFormer 相同的配置对象，使用以下字段：
            it_d_model          : 模型维度（默认 896）
            it_n_heads          : 注意力头数（默认 16）
            it_dropout          : dropout 率（默认 0.1）
            prefix_num          : 可学习查询数量 m（默认 25）
            num_vars            : 传感器通道数（默认 23）
            use_physics_id      : 是否启用 PhysicsIdentityEmbedding（默认 True）
            use_topology_bias   : 是否启用 TopologyVarBlock（默认 True）
            topology_threshold  : 拓扑偏置阈值（默认 2）
            use_positional_encoding: 是否启用位置编码（默认 True）
            use_variable_gate   : 是否启用问题条件化变量门控（默认 True）
    """

    def __init__(self, args):
        super().__init__()
        d_model    = args.it_d_model
        num_heads  = args.it_n_heads
        dropout    = getattr(args, 'it_dropout', 0.1)
        prefix_num = args.prefix_num

        # ── 可学习查询 token ──────────────────────────────────────────
        # Q_learn ∈ R^{m×d}，随机初始化
        # 与完整问题交互，保留问题中的所有 token 信息
        self.Q_learn = nn.Parameter(torch.randn(1, prefix_num, d_model) * 0.02)

        # ── 第一阶段交叉注意力（Q 与 H_q 交互） ───────────────────────
        # 让 Q_learn 从完整问题 H_q 中提取引导信息
        self.q_attn = QGTECrossAttention(
            d_model=d_model,
            num_heads=num_heads,
            attn_drop=dropout,
            proj_drop=dropout,
        )

        # ── 第二阶段交叉注意力（Q_conditioned 与 H_sem 交互） ────────
        # 在问题引导的基础上提取时序信息
        self.ts_attn = QGTECrossAttention(
            d_model=d_model,
            num_heads=num_heads,
            attn_drop=dropout,
            proj_drop=dropout,
        )

        # ── 前馈网络（Post-CrossAttn FFN） ────────────────────────────
        mlp_dim = d_model * 4
        self.ffn = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, d_model),
            nn.Dropout(dropout),
        )

        # ── 归一化层 ──────────────────────────────────────────────────
        self.norm_q   = nn.LayerNorm(d_model)   # 查询归一化
        self.norm_mem = nn.LayerNorm(d_model)   # 时序表示归一化
        self.norm_out = nn.LayerNorm(d_model)   # 输出归一化

        # ── 位置编码（复用 ITFormer 的编码器） ────────────────────────
        self.use_positional_encoding = getattr(args, 'use_positional_encoding', True)
        if self.use_positional_encoding:
            self.time_pos  = SinusoidalPositionalEncoding(d_model)
            self.cycle_pos = RotaryPositionalEncoding(d_model)

        # ── PS-Embedding（消融友好，复用 ITFormer 的实现） ────────────
        self.num_vars          = getattr(args, 'num_vars', 23)
        self.use_physics_id    = getattr(args, 'use_physics_id', True)
        self.use_topology_bias = getattr(args, 'use_topology_bias', True)

        if self.use_physics_id:
            self.physics_id_embed = PhysicsIdentityEmbedding(
                num_vars=self.num_vars,
                d_model=d_model,
            )

        if self.use_topology_bias:
            self.topology_var_block = TopologyVarBlock(
                d_model=d_model,
                num_heads=num_heads,
                num_vars=self.num_vars,
                threshold=getattr(args, 'topology_threshold', 2),
            )

        # ── Question-Conditioned Variable Gate（问题条件化变量门控） ────
        # 每个传感器通过轻量交叉注意力扫描完整问题，生成变量级门控权重
        # 避免 MeanPool 导致复杂问题逻辑关系坍塌
        self.use_variable_gate = getattr(args, 'use_variable_gate', True)

        if self.use_variable_gate:
            # 轻量交叉注意力：V_repr 查询 H_q（4 头，比主路 16 头更轻量）
            self.var_gate_attn = QGTECrossAttention(
                d_model=d_model,
                num_heads=4,
                attn_drop=dropout,
                proj_drop=dropout,
            )
            # 门控 MLP：d → d//4 → 1 → sigmoid
            self.gate_mlp = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model // 4),
                nn.GELU(),
                nn.Linear(d_model // 4, 1),
            )
            # ✅ 2. 门控网络的安全初始化 (放在 __init__ 函数的末尾)
            # ==========================================
            # 我们只需要干预最后一层 [3]，让它的初始输出严格贴近 0

            # 将最后一层的权重初始化为极小的值（保留极微弱的随机性用于打破对称性，但整体接近0）
            nn.init.xavier_normal_(self.gate_mlp[3].weight, gain=0.01)

            # 将最后一层的偏置严格设为 0
            nn.init.constant_(self.gate_mlp[3].bias, 0.0)

        self.prefix_num = prefix_num

    # ─────────────────────────────────────────────────────────────────────────
    # 内部辅助：对 memory 施加位置编码 + PS-Embedding
    # memory shape: [B, V, L, d]  （V=num_vars, L=num_patches）
    # ─────────────────────────────────────────────────────────────────────────
    def _encode_memory(self, memory: torch.Tensor,
                       stage=None) -> torch.Tensor:
        """
        对时序表示施加位置编码和 PS-Embedding。

        Args:
            memory : [B, V, L, d]
            stage  : 可选，与 ITFormer 兼容；若为 None 则统一用 time_pos
        Returns:
            [B, V, L, d]
        """
        # memory shape: [B, V, L, d]，其中 V=num_vars, L=num_patches
        # 与 ITFormer.forward 中 memory 的 [B, l, v, d]（l=num_vars, v=num_patches）完全一致
        B, V, L, d = memory.shape

        # ── 位置编码 ──────────────────────────────────────────────────
        if self.use_positional_encoding:
            if stage is not None:
                # 与 ITFormer 保持一致的 stage-aware 编码
                if torch.is_tensor(stage):
                    stage_list = stage.tolist()
                else:
                    stage_list = stage

                cycle_idx       = [i for i, s in enumerate(stage_list) if s not in (3, 4)]
                cross_cycle_idx = [i for i, s in enumerate(stage_list) if s in (3, 4)]
                original_indices = cycle_idx + cross_cycle_idx
                reorder_map      = {idx: i for i, idx in enumerate(original_indices)}
                reverse_indices  = [reorder_map[i] for i in range(len(stage_list))]

                processed = []
                if cycle_idx:
                    sub = memory[cycle_idx]          # [b, V, L, d]
                    b2  = len(cycle_idx)
                    # 沿 V 展开，对 L（patch）维度施加时间位置编码
                    sub = sub.view(b2 * V, L, d)
                    sub = sub + self.time_pos(sub)
                    sub = sub.view(b2, V, L, d)
                    processed.append((cycle_idx, sub))

                if cross_cycle_idx:
                    sub = memory[cross_cycle_idx]
                    b2  = len(cross_cycle_idx)
                    # 修复：应沿 V 展开，对 L（时间/Patch）维度施加周期位置编码
                    sub = sub.view(b2 * V, L, d)
                    sub = sub + self.cycle_pos(sub)
                    sub = sub.view(b2, V, L, d)
                    processed.append((cross_cycle_idx, sub))

                all_proc = torch.cat([m for _, m in processed], dim=0)
                memory   = all_proc[reverse_indices]
            else:
                # 无 stage 信息时统一用 time_pos（沿 patch 维度）
                memory = memory.view(B * V, L, d)
                memory = memory + self.time_pos(memory)
                memory = memory.view(B, V, L, d)


        # ── 1-A: Physical Identity Embedding ──────────────────────────
        if self.use_physics_id:
            E_id   = self.physics_id_embed()                  # [V, d]
            memory = memory + E_id[None, :, None, :]          # broadcast → [B, V, L, d]

        # ── 1-B: Topology Variable Attention ──────────────────────────
        # TopologyVarBlock 期望 [B, V, P, D]，memory 已是 [B, V, L, D]，直接传入
        if self.use_topology_bias:
            memory = self.topology_var_block(memory)          # [B, V, L, d]

        return memory  # [B, V, L, d]

    def forward_flat(
        self, H_q: torch.Tensor, H_sem_flat: torch.Tensor
    ) -> torch.Tensor:
        """
        Simplified forward pass for pre-processed, 3D semantic memory.
        This path bypasses internal PS-Embedding and variable gating, directly
        performing the core question-guided attention.

        Args:
            H_q        : 问题表示, [B, N, d] (经 query_project 投影后)
            H_sem_flat : 语义对齐后的时序表示, [B, P, d] (P=补丁数)

        Returns:
            H_fusion: [B, prefix_num, d]
        """
        B = H_q.shape[0]

        # ── Step 1: Normalize flat semantic memory ──────────────────
        H_sem_flat = self.norm_mem(H_sem_flat)

        # ── Step 2: Initialize learnable queries ──────────────────
        Q = self.Q_learn.expand(B, -1, -1)
        Q = self.norm_q(Q)

        # ── Step 3: Question-conditioning cross-attention ─────────
        # Q_learn 与完整问题 H_q 交互，提取问题相关信息
        Q_conditioned = Q + self.q_attn(Q, H_q)

        # ── Step 4: Time-extraction cross-attention ───────────────
        # Q_conditioned 与语义对齐后的时序表示 H_sem_flat 交互
        H_fusion = Q_conditioned + self.ts_attn(Q_conditioned, H_sem_flat)

        # ── Step 5: FFN and Output Norm ───────────────────────────
        H_fusion = H_fusion + self.ffn(H_fusion)
        return self.norm_out(H_fusion)

    def forward_from_encoded(
        self, H_q: torch.Tensor, encoded_memory_4d: torch.Tensor
    ) -> torch.Tensor:
        """
        从已经过 PS-Embedding 的 4D memory 出发，完整执行：
            Variable Gate → Flatten → 两阶段交叉注意力 → FFN → norm_out

        与 forward() 的区别：
            - 跳过 _encode_memory()（PS-Embedding 已在外部完成）
            - 保留 Variable Gate（与 forward() 完全一致）
            - 接受 4D memory，保留全通道信息（K/V = [B, V*P, d]）

        使用场景（TLM_QGTE_SPA）：
            enhanced_memory = H_T_gated + H_sem.unsqueeze(1)   # 广播相加
            it_embeds = qgte.forward_from_encoded(H_q, enhanced_memory)

        Args:
            H_q              : [B, N, d] — 问题表示（经 query_project 投影后）
            encoded_memory_4d: [B, V, P, d] — 已经过 PS-Embedding 的时序 memory

        Returns:
            H_fusion: [B, prefix_num, d]
        """
        B, V, P, d = encoded_memory_4d.shape

        # ── Step 1: Question-Conditioned Variable Gate ────────────────
        # 每个传感器通道扫描完整问题，生成通道级软门控权重
        if self.use_variable_gate:
            V_repr  = encoded_memory_4d.mean(dim=2)                           # [B, V, d]
            V_aware = V_repr + self.var_gate_attn(V_repr, H_q)                # [B, V, d]
            gate    = torch.tanh(self.gate_mlp(V_aware))                      # [B, V, 1]
            encoded_memory_4d = encoded_memory_4d * (1.0 + gate.unsqueeze(2)) # [B, V, P, d]

        # ── Step 2: Flatten + Normalize ──────────────────────────────
        # [B, V, P, d] → [B, V*P, d]（保留全通道信息作为 K/V）
        H_mem_flat = encoded_memory_4d.reshape(B, V * P, d)
        H_mem_flat = self.norm_mem(H_mem_flat)                                 # [B, V*P, d]

        # ── Step 3: 初始化可学习查询 ──────────────────────────────────
        Q = self.Q_learn.expand(B, -1, -1)                                     # [B, m, d]
        Q = self.norm_q(Q)

        # ── Step 4: Stage-1 交叉注意力 — Q 与完整问题 H_q 交互 ──────
        Q_conditioned = Q + self.q_attn(Q, H_q)                               # [B, m, d]

        # ── Step 5: Stage-2 交叉注意力 — Q_conditioned 与全通道 memory ─
        H_fusion = Q_conditioned + self.ts_attn(Q_conditioned, H_mem_flat)    # [B, m, d]

        # ── Step 6: FFN + Output Norm ────────────────────────────────
        H_fusion = H_fusion + self.ffn(H_fusion)
        return self.norm_out(H_fusion)                                         # [B, prefix_num, d]

    def forward(self, H_q: torch.Tensor,
                H_sem: torch.Tensor,
                stage=None,
                attn_mask=None) -> torch.Tensor:
        """
        Two-stage Question-Guided Extraction:
            Stage 1: Q_learn → 与 H_q 交互 → Q_conditioned
            Stage 2: Q_conditioned → 与 H_sem 交互 → H_fusion

        Args:
            H_q  : 问题表示，[B, N, d]（经 query_project 投影后）
            H_sem: 时序表示，[B, V, L, d] 或 [B, L, V, d]（经 ts_project 投影后）
                   与 ITFormer 保持一致，接受 [B, L, V, d] 格式
            stage: 可选，与 ITFormer 接口兼容（QGTE 内部用于位置编码）
            attn_mask: 保留参数，当前未使用（接口兼容）

        Returns:
            H_fusion: [B, prefix_num, d]
        """
        B = H_q.shape[0]

        # ── Step 1: 对时序表示施加位置编码 + PS-Embedding ────────────
        # H_sem 输入格式：[B, L, V, d]（与 ITFormer 一致）
        H_sem = self._encode_memory(H_sem, stage)   # [B, V, L, d]

        # ── Step 1.5: Question-Conditioned Variable Gate ─────────────
        # 每个传感器主动扫描完整问题，提取与自身相关的语义信息，
        # 生成变量级门控权重，对 H_sem 进行软过滤
        if self.use_variable_gate:
            V_repr = H_sem.mean(dim=2)                              # [B, V, d]
            V_aware = V_repr + self.var_gate_attn(V_repr, H_q)     # [B, V, d] 残差
            gate = torch.tanh(self.gate_mlp(V_aware))            # [B, V, 1]
            H_sem = H_sem * (1.0 + gate.unsqueeze(2))                       # [B, V, L, d]

        # ── Step 2: 展平时序表示为序列 ───────────────────────────────
        # [B, V, L, d] → [B, V*L, d]
        B2, V, L, d = H_sem.shape
        H_sem_flat = H_sem.reshape(B2, V * L, d)
        H_sem_flat = self.norm_mem(H_sem_flat)

        # ── Step 3: 初始化可学习查询 ────────────────────────────────
        # Q_learn ∈ R^{m×d}，广播到批大小
        Q = self.Q_learn.expand(B, -1, -1)  # [B, m, d]
        Q = self.norm_q(Q)

        # ── Step 4: 第一阶段交叉注意力 - 问题引导 ─────────────────────
        # Q_learn 与完整问题 H_q 交互，提取问题相关信息
        # Q: [B, m, d]，K/V: [B, N, d]
        Q_conditioned = Q + self.q_attn(Q, H_q)  # 残差连接 [B, m, d]

        # ── Step 5: 第二阶段交叉注意力 - 时序提取 ─────────────────────
        # Q_conditioned 与时序表示 H_sem_flat 交互，提取时序信息
        # Q: [B, m, d]，K/V: [B, V*L, d]
        H_fusion = Q_conditioned + self.ts_attn(Q_conditioned, H_sem_flat)  # [B, m, d]

        # ── Step 6: FFN ──────────────────────────────────────────────
        H_fusion = H_fusion + self.ffn(H_fusion)

        # ── Step 7: 输出归一化 ───────────────────────────────────────
        H_fusion = self.norm_out(H_fusion)

        return H_fusion  # [B, prefix_num, d]


# ══════════════════════════════════════════════════════════════════════════════
#  QGTEFormerV2 — 多层堆叠增强版
#  相比 V1 的核心改进：
#    ① N 层堆叠（默认 it_layers=2），每层 = self-attn + 2×cross-attn + FFN
#    ② Query 自注意力：让 25 个 prefix-token 相互交互，学习联合表示
#    ③ Pre-norm 架构：每个子模块前先 LayerNorm，梯度更稳定
#    ④ DropPath 随机深度正则化（类似 Dropout 但作用于路径级别）
#    ⑤ 保留 V1 全部 PS-Embedding + Variable Gate（接口完全兼容）
# ══════════════════════════════════════════════════════════════════════════════

class QGTEBlock(nn.Module):
    """
    单个 QGTE Transformer Block（Pre-norm + DropPath）。

    信号流（每步均含残差连接）：
        ┌─── Q 自注意力 ─────────────────────────────────┐
        │  Q → LayerNorm → SelfAttn → DropPath → +Q      │
        └────────────────────────────────────────────────┘
        ┌─── 问题引导交叉注意力（Q × H_q）───────────────┐
        │  Q → LayerNorm → CrossAttn(H_q) → DropPath → +Q│
        └────────────────────────────────────────────────┘
        ┌─── 时序提取交叉注意力（Q × H_sem）─────────────┐
        │  Q → LayerNorm → CrossAttn(H_sem) → DropPath → +Q│
        └────────────────────────────────────────────────┘
        ┌─── 前馈网络 ───────────────────────────────────┐
        │  Q → LayerNorm → FFN → DropPath → +Q           │
        └────────────────────────────────────────────────┘

    Args:
        d_model   : 模型维度
        num_heads : 注意力头数
        dropout   : Dropout 概率
        drop_path : DropPath 概率（随机深度，越深的层越大）
        mlp_ratio : FFN 维度扩张比（默认 4×）
    """

    def __init__(self, d_model: int, num_heads: int,
                 dropout: float = 0.1, drop_path: float = 0.,
                 mlp_ratio: float = 4.0,
                 use_question_guidance: bool = True,
                 use_query_self_attention: bool = True):
        super().__init__()
        self.use_question_guidance = use_question_guidance
        self.use_query_self_attention = use_query_self_attention

        # ── Pre-norm 层（4 个子模块各一个）────────────────────────────
        self.norm_self = nn.LayerNorm(d_model)    # 自注意力前归一化
        self.norm_q    = nn.LayerNorm(d_model)    # 问题交叉注意力前归一化（Q侧）
        self.norm_hq   = nn.LayerNorm(d_model)    # 问题交叉注意力前归一化（H_q侧）
        self.norm_ts   = nn.LayerNorm(d_model)    # 时序交叉注意力前归一化（Q侧）
        self.norm_hs   = nn.LayerNorm(d_model)    # 时序交叉注意力前归一化（H_sem侧）
        self.norm_ffn  = nn.LayerNorm(d_model)    # FFN 前归一化

        # ── 三个注意力模块 ────────────────────────────────────────────
        self.self_attn = QGTECrossAttention(d_model, num_heads, dropout, dropout)
        self.q_attn    = QGTECrossAttention(d_model, num_heads, dropout, dropout)
        self.ts_attn   = QGTECrossAttention(d_model, num_heads, dropout, dropout)

        # ── FFN ──────────────────────────────────────────────────────
        mlp_dim = int(d_model * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, d_model),
            nn.Dropout(dropout),
        )

        # ── DropPath 随机深度 ─────────────────────────────────────────
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, Q: torch.Tensor,
                H_q: torch.Tensor,
                H_sem: torch.Tensor) -> torch.Tensor:
        """
        Args:
            Q    : [B, m, d] — 可学习查询 token（m = prefix_num）
            H_q  : [B, N, d] — 问题表示（经 query_project 后）
            H_sem: [B, S, d] — 展平时序表示（S = V*L，经 norm_mem 后）
        Returns:
            Q    : [B, m, d] — 更新后的查询
        """
        # ① Q 自注意力：让 prefix-token 相互感知，学习联合表示
        if self.use_query_self_attention:
            Q_n = self.norm_self(Q)
            Q   = Q + self.drop_path(self.self_attn(Q_n, Q_n))

        # ② 问题引导交叉注意力：Q 从完整问题 H_q 中吸收语义条件
        if self.use_question_guidance:
            Q = Q + self.drop_path(
                self.q_attn(self.norm_q(Q), self.norm_hq(H_q))
            )

        # ③ 时序提取交叉注意力：在问题条件化后提取时序信号
        Q   = Q + self.drop_path(self.ts_attn(self.norm_ts(Q), self.norm_hs(H_sem)))

        # ④ FFN：逐 token 非线性变换
        Q   = Q + self.drop_path(self.ffn(self.norm_ffn(Q)))

        return Q


class QGTEFormerV2(nn.Module):
    """
    QGTEFormerV2 — 多层堆叠增强版 QGTE（推荐替代 QGTEFormer V1）。

    与 QGTEFormer (V1) 的区别：
      ✅ N 层堆叠 QGTEBlock（默认 it_layers=2，每层含 self+2×cross+FFN）
      ✅ Query 自注意力（V1 无此机制）
      ✅ Pre-norm 架构（V1 使用 post-norm）
      ✅ DropPath 随机深度正则化（V1 仅有普通 Dropout）
      ✅ 完全保留 V1 的 PS-Embedding + Variable Gate（向下兼容）

    接口与 QGTEFormer 完全相同，替换方式：
        # 原来
        self.qgte = QGTEFormer(ts_config)
        # 改为
        self.qgte = QGTEFormerV2(ts_config)
    """

    def __init__(self, args):
        super().__init__()
        d_model    = args.it_d_model
        num_heads  = args.it_n_heads
        dropout    = getattr(args, 'it_dropout', 0.1)
        prefix_num = args.prefix_num
        n_layers   = getattr(args, 'it_layers', 2)
        self.use_question_guidance = getattr(args, 'use_question_guidance', True)
        self.use_query_self_attention = getattr(
            args, 'use_query_self_attention', True
        )

        # ── 可学习查询 token ──────────────────────────────────────────
        self.Q_learn = nn.Parameter(torch.randn(1, prefix_num, d_model) * 0.02)

        # ── 多层堆叠 QGTEBlock（随机深度线性增长）────────────────────
        # 第 0 层 drop_path=0，第 N-1 层 drop_path=0.1，线性插值
        dpr = [x.item() for x in torch.linspace(0., 0.1, n_layers)]
        self.blocks = nn.ModuleList([
            QGTEBlock(
                d_model   = d_model,
                num_heads = num_heads,
                dropout   = dropout,
                drop_path = dpr[i],
                mlp_ratio = 4.0,
                use_question_guidance=self.use_question_guidance,
                use_query_self_attention=self.use_query_self_attention,
            )
            for i in range(n_layers)
        ])

        # ── 归一化层 ──────────────────────────────────────────────────
        self.norm_mem = nn.LayerNorm(d_model)   # 展平时序 memory 归一化
        self.norm_out = nn.LayerNorm(d_model)   # 最终输出归一化

        # ── 位置编码（与 V1 完全一致） ─────────────────────────────────
        self.use_positional_encoding = getattr(args, 'use_positional_encoding', True)
        if self.use_positional_encoding:
            self.time_pos  = SinusoidalPositionalEncoding(d_model)
            self.cycle_pos = RotaryPositionalEncoding(d_model)

        # ── PS-Embedding（与 V1 完全一致） ─────────────────────────────
        self.num_vars          = getattr(args, 'num_vars', 23)
        self.use_physics_id    = getattr(args, 'use_physics_id', True)
        self.use_topology_bias = getattr(args, 'use_topology_bias', True)

        if self.use_physics_id:
            self.physics_id_embed = PhysicsIdentityEmbedding(
                num_vars=self.num_vars, d_model=d_model)

        if self.use_topology_bias:
            self.topology_var_block = TopologyVarBlock(
                d_model=d_model, num_heads=num_heads,
                num_vars=self.num_vars,
                threshold=getattr(args, 'topology_threshold', 2))

        # ── Variable Gate（与 V1 完全一致） ────────────────────────────
        self.use_variable_gate = getattr(args, 'use_variable_gate', True)
        if self.use_variable_gate:
            self.var_gate_attn = QGTECrossAttention(
                d_model=d_model, num_heads=4,
                attn_drop=dropout, proj_drop=dropout)
            self.gate_mlp = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model // 4),
                nn.GELU(),
                nn.Linear(d_model // 4, 1),
            )
            nn.init.xavier_normal_(self.gate_mlp[3].weight, gain=0.01)
            nn.init.constant_(self.gate_mlp[3].bias, 0.0)

        self._apply_ablation_freezing()

        self.prefix_num = prefix_num

    @staticmethod
    def _freeze_module(module: nn.Module) -> None:
        for param in module.parameters():
            param.requires_grad = False

    def _apply_ablation_freezing(self) -> None:
        for block in self.blocks:
            if not self.use_query_self_attention:
                self._freeze_module(block.self_attn)
                self._freeze_module(block.norm_self)
            if not self.use_question_guidance:
                self._freeze_module(block.q_attn)
                self._freeze_module(block.norm_q)
                self._freeze_module(block.norm_hq)

        if self.use_variable_gate and not self.use_question_guidance:
            self._freeze_module(self.var_gate_attn)

    # ── 复用 V1 的 _encode_memory（逻辑完全相同） ─────────────────────
    def _encode_memory(self, memory: torch.Tensor, stage=None) -> torch.Tensor:
        """与 QGTEFormer._encode_memory 逻辑完全相同，对时序 memory 施加 PS-Embedding。"""
        B, V, L, d = memory.shape

        if self.use_positional_encoding:
            if stage is not None:
                stage_list = stage.tolist() if torch.is_tensor(stage) else stage
                cycle_idx       = [i for i, s in enumerate(stage_list) if s not in (3, 4)]
                cross_cycle_idx = [i for i, s in enumerate(stage_list) if s in (3, 4)]
                original_indices = cycle_idx + cross_cycle_idx
                reorder_map      = {idx: i for i, idx in enumerate(original_indices)}
                reverse_indices  = [reorder_map[i] for i in range(len(stage_list))]

                processed = []
                if cycle_idx:
                    sub = memory[cycle_idx].view(len(cycle_idx) * V, L, d)
                    sub = sub + self.time_pos(sub)
                    processed.append((cycle_idx, sub.view(len(cycle_idx), V, L, d)))
                if cross_cycle_idx:
                    sub = memory[cross_cycle_idx].view(len(cross_cycle_idx) * V, L, d)
                    sub = sub + self.cycle_pos(sub)
                    processed.append((cross_cycle_idx, sub.view(len(cross_cycle_idx), V, L, d)))

                all_proc = torch.cat([m for _, m in processed], dim=0)
                memory   = all_proc[reverse_indices]
            else:
                memory = memory.view(B * V, L, d) + self.time_pos(memory.view(B * V, L, d))
                memory = memory.view(B, V, L, d)


        if self.use_physics_id:
            memory = memory + self.physics_id_embed()[None, :, None, :]

        if self.use_topology_bias:
            memory = self.topology_var_block(memory)

        return memory

    def forward(self, H_q: torch.Tensor, H_sem: torch.Tensor,
                stage=None, attn_mask=None) -> torch.Tensor:
        """
        与 QGTEFormer.forward 接口完全相同。

        Args:
            H_q  : [B, N, d] — 问题表示（经 query_project 投影后）
            H_sem: [B, V, L, d] — 时序表示（经 ts_project 投影后）
            stage: 可选阶段标识（用于位置编码）
        Returns:
            [B, prefix_num, d]
        """
        B = H_q.shape[0]

        # ── 1. PS-Embedding ──────────────────────────────────────────
        H_sem = self._encode_memory(H_sem, stage)   # [B, V, L, d]

        # ── 2. Variable Gate ─────────────────────────────────────────
        if self.use_variable_gate:
            V_repr  = H_sem.mean(dim=2)                           # [B, V, d]
            V_aware = V_repr + self.var_gate_attn(V_repr, H_q)   # [B, V, d]
            gate    = torch.tanh(self.gate_mlp(V_aware))          # [B, V, 1]
            H_sem   = H_sem * (1.0 + gate.unsqueeze(2))           # [B, V, L, d]

        # ── 3. Flatten + Norm ────────────────────────────────────────
        B2, V, L, d = H_sem.shape
        H_sem_flat = self.norm_mem(H_sem.reshape(B2, V * L, d))   # [B, V*L, d]

        # ── 4. 初始化可学习查询 ──────────────────────────────────────
        Q = self.Q_learn.expand(B, -1, -1)   # [B, m, d]

        # ── 5. N 层 QGTEBlock 堆叠 ───────────────────────────────────
        for block in self.blocks:
            Q = block(Q, H_q, H_sem_flat)

        return self.norm_out(Q)  # [B, prefix_num, d]

    def forward_from_encoded(self, H_q: torch.Tensor,
                              encoded_memory_4d: torch.Tensor) -> torch.Tensor:
        """
        从已经过 PS-Embedding 的 4D memory 出发（供 TLM_QGTE_SPA 调用）。
        与 QGTEFormer.forward_from_encoded 接口完全相同。
        """
        B, V, P, d = encoded_memory_4d.shape

        if self.use_variable_gate:
            V_repr  = encoded_memory_4d.mean(dim=2)
            V_aware = V_repr
            if self.use_question_guidance:
                V_aware = V_aware + self.var_gate_attn(V_repr, H_q)
            gate    = torch.tanh(self.gate_mlp(V_aware))
            encoded_memory_4d = encoded_memory_4d * (1.0 + gate.unsqueeze(2))

        H_mem_flat = self.norm_mem(encoded_memory_4d.reshape(B, V * P, d))
        Q = self.Q_learn.expand(B, -1, -1)

        for block in self.blocks:
            Q = block(Q, H_q, H_mem_flat)

        return self.norm_out(Q)


def count_parameters(model):
    """统计可训练参数量。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    class Args:
        it_d_model              = 896
        it_n_heads              = 16
        it_layers               = 2
        it_dropout              = 0.1
        prefix_num              = 25
        num_vars                = 23
        use_physics_id          = True
        use_topology_bias       = True
        topology_threshold      = 2
        use_positional_encoding = True
        use_variable_gate       = True

    args = Args()

    # ── QGTEFormer (V1) smoke test ────────────────────────────────
    v1 = QGTEFormer(args)
    print(f"QGTEFormer (V1) params: {count_parameters(v1):,}")

    # ── QGTEFormerV2 smoke test ───────────────────────────────────
    v2 = QGTEFormerV2(args)
    print(f"QGTEFormerV2   params: {count_parameters(v2):,}")

    B, N, D = 2, 18, args.it_d_model
    H_q   = torch.randn(B, N, D)
    H_sem = torch.randn(B, args.num_vars, 8, D)
    stage = torch.tensor([1, 2])

    out_v1 = v1(H_q, H_sem, stage)
    out_v2 = v2(H_q, H_sem, stage)
    print(f"V1 output: {out_v1.shape}")   # [2, 25, 896]
    print(f"V2 output: {out_v2.shape}")   # [2, 25, 896]
