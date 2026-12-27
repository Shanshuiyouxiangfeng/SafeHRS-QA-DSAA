"""
SPA_Module.py — Semantic Prototype Aligner (语义原型对齐器)
============================================================
设计参考:
  - SELLM  : 全局词表原型的构造思路（vocabulary-driven prototype）
  - TSCC   : 跨模态注意力 + VAE 语义分解 + 门控融合的实现范式

核心模块:
  GlobalSemanticPrototype   — 基于 PCA/SVD 的冻结全局语义质心 [K_g, d]
                              代表 LLM 原生语义流形，稳定不变（Frozen Base Manifold）
  DomainSemanticPrototype   — 加氢站领域词可训练残差锚点 [K_d, d]
                              提供任务自适应的专业语义（Trainable Specialist Anchor）
  PrototypeFusion           — concat 融合 → S_proto [K_g+K_d, d]
  CrossModalAttention       — Q=time_feat, K/V=S_proto → aligned [B, P, d]
  VAE                       — 语义分解: aligned → clean_sem + residual
  GatedFusion               — TSCC 风格门控融合
  SemanticPrototypeAligner  — 完整流程: CrossAttn → VAE → GatedFusion×2 → ReZero

完整信号流:
  time_feat [B, P, d]  ← H_T.mean(dim=1)（PS-Embedding + Variable Gate 之后）
  S_proto   [K_total, d]
    ↓ CrossModalAttention
  aligned [B, P, d]
    ↓ VAE
  clean_sem [B, P, d], noise [B, P, d], mu, logvar
    ↓ GatedFusion(time_feat, clean_sem)  + GatedFusion(time_feat, noise)
  H_sem_raw [B, P, d]
    ↓ ReZero: H_sem = time_feat + gate_alpha * (H_sem_raw - time_feat)
  H_sem [B, P, d]

ReZero 保证 Epoch 0 时 gate_alpha=0，原始物理特征 100% 穿透，避免训练初期崩溃。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple


# ══════════════════════════════════════════════════════════════════════════════
#  HRS 加氢站领域词表（26 词）
#  覆盖: 物理量 / 设备 / 状态 / 告警等级 / 传感器通道名
#  在 __init__ 中离线预处理，forward 中直接使用固定 buffer，避免变长循环
# ══════════════════════════════════════════════════════════════════════════════

HRS_DOMAIN_WORDS: List[str] = [
    # 物理量
    "pressure", "temperature", "vibration", "gas", "flame", "flow",
    # 核心设备
    "compressor", "hydrogen", "tank", "valve", "pipeline", "sensor",
    # 操作状态
    "stable", "rising", "falling", "leak", "discharge", "storage",
    # 告警与安全
    "abnormal", "warning", "normal", "safety", "relief",
    # 告警等级
    "minor", "severe", "emergency",
    # 加氢站通道名（复合词，tokenizer 会切多片段，由 __init__ 离线 mean-pool）
    "precooling",
]
# 共 26 词


# ══════════════════════════════════════════════════════════════════════════════
#  1. GlobalSemanticPrototype — 冻结全局语义质心（PCA 提取）
# ══════════════════════════════════════════════════════════════════════════════

class GlobalSemanticPrototype(nn.Module):
    """
    全局语义质心 — Frozen Base Manifold（冻结，不参与梯度）

    原理（SELLM 风格 + PCA 优化）：
        对冻结词表矩阵 W ∈ ℝ^{V×d} 进行随机化截断 PCA（torch.pca_lowrank），
        提取前 K_g 个主方向（右奇异向量）作为语义质心：

            S_global = V_pca^T ∈ ℝ^{K_g × d}

        这些向量张成 LLM 嵌入空间的 K_g 个主语义方向，
        代表通用语言流形，提供稳定、不可动摇的宏观参照系。

    注意:
        - 全部冻结，register_buffer，不参与任何梯度更新
        - 在 initialize_from_llm() 中一次性计算，forward 仅返回 buffer
        - 相比 SELLM 的 proto_fc（Linear(V, K_g)，约 9.7M 可训参数），
          本方案零额外参数，语义更稳定
    """

    def __init__(self, d_model: int, k_global: int = 64):
        super().__init__()
        self.K_g = k_global
        self.d_model = d_model
        # 占位 buffer，由 initialize_from_llm 填充
        self.register_buffer("S_global", torch.zeros(k_global, d_model), persistent=True)
        self._initialized = False

    @torch.no_grad()
    def initialize_from_llm(self, word_weight: torch.Tensor) -> None:
        """
        离线 PCA，提取前 K_g 个主方向作为全局语义质心。

        Args:
            word_weight: [V, d_llm] 冻结 LLM 词表 embedding 矩阵

        技术细节:
            - 使用 torch.pca_lowrank（随机化 SVD 近似），内存高效
              即使 V=150K, d=896 也可快速完成
            - niter=4 次幂迭代，平衡精度与速度
            - 右奇异向量 V_pca^T [K_g, d] 作为 S_global
        """
        d_llm = word_weight.shape[1]
        if d_llm != self.d_model:
            raise ValueError(
                f"GlobalSemanticPrototype: d_model 不匹配！"
                f"word_weight.d={d_llm}，模型 d_model={self.d_model}。"
                f"请确保 ts_config.it_d_model == llm_config.hidden_size。"
            )

        wf = word_weight.float().detach()  # 转 float32 保证数值稳定性

        # 禁用 autocast，防止在混合精度下内部运算被转为 BFloat16 从而导致 QR 分解失败
        device_type = wf.device.type if wf.device.type in ('cuda', 'cpu', 'xpu', 'musa') else 'cuda'
        with torch.autocast(device_type=device_type, enabled=False):
            # 随机化截断 PCA
            # _: [V, K_g] (left singular vectors, 不需要)
            # __: [K_g] (singular values, 不需要)
            # V_pca: [d, K_g] (right singular vectors)
            _, _, V_pca = torch.pca_lowrank(wf, q=self.K_g, center=True, niter=4)
        S_global = V_pca.T  # [K_g, d] — K_g 个主语义方向

        self.S_global.copy_(S_global.to(word_weight.dtype))
        self._initialized = True

    def forward(self) -> torch.Tensor:
        """返回冻结的全局语义质心 [K_g, d_model]"""
        return self.S_global  # 纯 buffer，无梯度


# ══════════════════════════════════════════════════════════════════════════════
#  2. DomainSemanticPrototype — 可训练领域词锚点（残差设计）
# ══════════════════════════════════════════════════════════════════════════════

class DomainSemanticPrototype(nn.Module):
    """
    加氢站领域语义锚点 — Trainable Specialist Anchor

    设计:
        1. 离线预处理（__init__ 中完成，防止 forward 变长循环）：
               tokenize(HRS_DOMAIN_WORDS) → mean-pool → domain_base ∈ ℝ^{K_d×d}
               domain_base 注册为 frozen buffer
        2. 可训练残差：
               domain_residual ∈ ℝ^{K_d×d}（nn.Parameter，零初始化 + 小随机扰动）
               S_domain = domain_base + domain_residual
        3. forward 输出：S_domain [K_d, d_model]

    变长 Tokenizer 防御:
        领域词（如 "precooling", "compressor"）可能被切成多个 sub-token，
        __init__ 中统一离线计算并 mean-pool 成单一向量，
        保证 buffer 形状 [K_d, d] 固定不变，不在 forward 中执行变长操作。
    """

    def __init__(self, d_model: int, domain_words: Optional[List[str]] = None):
        super().__init__()
        self.words = domain_words or HRS_DOMAIN_WORDS
        self.K_d = len(self.words)
        self.d_model = d_model

        # 占位 buffer（由 initialize_from_llm 填充）
        self.register_buffer("domain_base", torch.zeros(self.K_d, d_model), persistent=True)

        # 可训练残差（零初始化 + 极小扰动，保证训练初期不破坏语义锚点）
        self.domain_residual = nn.Parameter(torch.zeros(self.K_d, d_model))
        nn.init.normal_(self.domain_residual, std=0.01)

        self._initialized = False

    @torch.no_grad()
    def initialize_from_llm(self, word_weight: torch.Tensor, tokenizer) -> None:
        """
        离线提取领域词 embedding，mean-pool 后固化为 frozen buffer。

        Args:
            word_weight: [V, d_llm] 冻结 LLM 词表 embedding 矩阵
            tokenizer  : HuggingFace tokenizer（用于将词转 token ids）

        变长处理策略:
            - 单 token 词：直接取对应 embedding
            - 多 token 词：取所有 sub-token embedding 的均值
            - 未知词（无有效 id）：保留零向量
        """
        d_llm = word_weight.shape[1]
        if d_llm != self.d_model:
            raise ValueError(
                f"DomainSemanticPrototype: d_model 不匹配！"
                f"word_weight.d={d_llm}，模型 d_model={self.d_model}。"
            )

        domain_base = torch.zeros(self.K_d, d_llm, dtype=word_weight.dtype)

        for i, word in enumerate(self.words):
            # 离线 tokenize（禁止 forward 中执行此操作）
            token_ids = tokenizer.encode(word, add_special_tokens=False)
            # 过滤超范围 id（防御性校验）
            valid_ids = [tid for tid in token_ids if 0 <= tid < word_weight.shape[0]]
            if not valid_ids:
                # 未知词，保留零向量（不常见，加氢站词汇通常在词表中）
                continue
            ids_tensor = torch.tensor(valid_ids, dtype=torch.long)
            # Mean-pool：多 sub-token 场景下平均所有片段 embedding
            domain_base[i] = word_weight[ids_tensor].mean(dim=0)

        self.domain_base.copy_(domain_base)
        self._initialized = True

    def forward(self) -> torch.Tensor:
        """
        返回 K_d 个可微调领域语义锚点 [K_d, d_model]。

        S_domain = domain_base（冻结）+ domain_residual（可训）
        残差设计保证:
            - 训练初期：domain_residual ≈ 0，语义严格来自 LLM 词表
            - 训练后期：残差自适应调整，偏向任务特定语义
        """
        return self.domain_base + self.domain_residual  # [K_d, d_model]


# ══════════════════════════════════════════════════════════════════════════════
#  3. PrototypeFusion — Token-level Concatenation 融合
# ══════════════════════════════════════════════════════════════════════════════

class PrototypeFusion(nn.Module):
    """
    融合全局质心 S_global 和领域锚点 S_domain：

        S_proto = LayerNorm( concat(S_global, S_domain) )  ∈ ℝ^{K_total × d}
        K_total = K_g + K_d

    使用 Token-level Concatenation（用户指定），保留两类原型的独立性，
    后续 CrossModalAttention 可以独立地关注不同类型的原型。
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        S_global: Optional[torch.Tensor] = None,  # [K_g, d]
        S_domain: Optional[torch.Tensor] = None,  # [K_d, d]
    ) -> torch.Tensor:
        """
        Returns:
            S_proto: [K_g + K_d, d] — 融合后的原型集合
        """
        # concat 沿 token 维度拼接
        proto_parts = [p for p in (S_global, S_domain) if p is not None]
        if not proto_parts:
            raise ValueError("PrototypeFusion requires at least one prototype source.")
        S_proto = torch.cat(proto_parts, dim=0)  # [K_total, d]
        return self.norm(S_proto)                          # [K_total, d]


# ══════════════════════════════════════════════════════════════════════════════
#  4. CrossModalAttention — 时序特征对齐到语义原型空间（参考 TSCC）
# ══════════════════════════════════════════════════════════════════════════════

class CrossModalAttention(nn.Module):
    """
    跨模态注意力：以时序特征为 Q，以语义原型为 K/V，
    将时序特征对齐到语义原型所在的语言空间。

    参考 TSCC.CrossModalAttention，但泛化为支持批量原型：
        Q  = q_proj(time_feat)  [B, P, d]
        K  = k_proj(S_proto)    [1, K, d] → broadcast → [B, K, d]
        V  = v_proj(S_proto)    [1, K, d] → broadcast → [B, K, d]
        aligned = softmax(QK^T / √d) · V  [B, P, d]
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model
        self.scale   = d_model ** -0.5

        self.q_proj = nn.Linear(d_model, d_model, bias=True)
        self.k_proj = nn.Linear(d_model, d_model, bias=True)
        self.v_proj = nn.Linear(d_model, d_model, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=True)

    def forward(
        self,
        time_feat: torch.Tensor,   # [B, P, d]
        S_proto:   torch.Tensor,   # [K, d]（无 batch 维，由此模块广播）
    ) -> torch.Tensor:
        """
        Args:
            time_feat: [B, P, d] — patch-level 时序特征（通道均值后）
            S_proto  : [K, d]    — 语义原型（全局 + 领域拼接）

        Returns:
            aligned: [B, P, d] — 对齐到语义空间的时序特征
        """
        B, P, d = time_feat.shape
        K = S_proto.shape[0]

        # 广播原型到 batch 维度
        proto_b = S_proto.unsqueeze(0).expand(B, -1, -1)  # [B, K, d]

        Q = self.q_proj(time_feat)  # [B, P, d]
        K_ = self.k_proj(proto_b)   # [B, K, d]
        V_ = self.v_proj(proto_b)   # [B, K, d]

        # [B, P, d] × [B, d, K] → [B, P, K]
        attn = torch.matmul(Q, K_.transpose(-1, -2)) * self.scale
        attn = F.softmax(attn, dim=-1)

        # [B, P, K] × [B, K, d] → [B, P, d]
        aligned = torch.matmul(attn, V_)
        return self.out_proj(aligned)  # [B, P, d]


# ══════════════════════════════════════════════════════════════════════════════
#  5. VAE — 语义分解（参考 TSCC.VAE，参数化 latent_dim / hidden_dim）
# ══════════════════════════════════════════════════════════════════════════════

class VAE(nn.Module):
    """
    变分自编码器：将对齐后的时序语义分解为 clean + residual 两个子空间。

    输入: aligned [B, P, d_model]（CrossModalAttention 的输出）
    输出:
        noise       : [B, P, d_model]  — 残差（aligned - reconstructed）
        reconstructed: [B, P, d_model] — 重建的 clean 语义
        mu           : [B, P, latent_dim]
        logvar       : [B, P, latent_dim]

    与 TSCC.VAE 的区别：
        - input_dim/latent_dim/hidden_dim 全部由 config 控制
        - 支持序列输入 [B, P, d]（逐 patch 编解码）
    """

    def __init__(self, d_model: int, latent_dim: int = 64, hidden_dim: int = 256):
        super().__init__()
        self.d_model    = d_model
        self.latent_dim = latent_dim

        # Encoder: d_model → hidden_dim → latent_dim
        self.encoder = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
        )
        self.fc_mu     = nn.Linear(hidden_dim // 2, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim // 2, latent_dim)

        # Decoder: latent_dim → hidden_dim → d_model
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, d_model),
        )

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """重参数化技巧: z = mu + eps * std"""
        if not self.training:
            return mu
        std = torch.exp(0.5 * logvar).clamp(max=10.)  # 数值稳定
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [B, P, d_model] — CrossModalAttention 对齐后的特征

        Returns:
            noise        : [B, P, d_model] — 残差（x - reconstructed）
            reconstructed: [B, P, d_model] — VAE 重建的 clean 语义
            mu           : [B, P, latent_dim]
            logvar       : [B, P, latent_dim]
        """
        h = self.encoder(x)                   # [B, P, hidden//2]
        mu, logvar = self.fc_mu(h), self.fc_logvar(h)  # [B, P, latent_dim]

        logvar = logvar.clamp(min=-10., max=10.)  # 数值稳定

        z = self.reparameterize(mu, logvar)   # [B, P, latent_dim]
        reconstructed = self.decoder(z)       # [B, P, d_model]

        noise = x - reconstructed             # [B, P, d_model]
        return noise, reconstructed, mu, logvar


# ══════════════════════════════════════════════════════════════════════════════
#  6. GatedFusion — 门控融合（参考 TSCC.GatedFusion，去掉 Top-K 词表选择）
# ══════════════════════════════════════════════════════════════════════════════

class GatedFusion(nn.Module):
    """
    门控融合：将时序特征与语义分量（clean 或 residual）融合。

    参考 TSCC.GatedFusion，简化为纯特征级融合（不再做 Top-K 词表选择，
    因为语义原型选择已在上游 CrossModalAttention + VAE 完成）。

        gate    = Sigmoid(Linear_cat([time_feat, text_feat]))  [B, P, d]
        fused   = gate * time_feat + (1 - gate) * text_feat    [B, P, d]
        output  = out_proj(fused)                              [B, P, d]

    初始化策略:
        gate_net 的最后一层（Linear）偏置初始化为 0，
        配合外层的 ReZero gate_alpha=0，确保训练初期模型稳定。
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.gate_net = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Linear(d_model, d_model)

        # 安全初始化：gate 初始接近 0.5（中性门控），让 out_proj 决定权重
        nn.init.zeros_(self.gate_net[0].bias)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        time_feat: torch.Tensor,  # [B, P, d] — 原始时序特征
        text_feat: torch.Tensor,  # [B, P, d] — 语义分量（clean 或 residual）
    ) -> torch.Tensor:
        """
        Returns:
            fused: [B, P, d]
        """
        # [B, P, 2d] → gate [B, P, d]
        combined = torch.cat([time_feat, text_feat], dim=-1)
        gate  = self.gate_net(combined)

        fused = gate * time_feat + (1.0 - gate) * text_feat  # [B, P, d]
        return self.out_proj(fused)


# ══════════════════════════════════════════════════════════════════════════════
#  7. SemanticPrototypeAligner — 完整 SPA 主流程
# ══════════════════════════════════════════════════════════════════════════════

class SemanticPrototypeAligner(nn.Module):
    """
    语义原型对齐器 (SPA) — 完整流程:
        CrossModalAttention → VAE → GatedFusion × 2 → ReZero

    信号流:
        time_feat [B, P, d]  ← H_T.mean(dim=1)
        S_proto   [K_total, d]
            ↓ CrossModalAttention (Q=time, K/V=proto)
        aligned [B, P, d]
            ↓ VAE → clean_sem + noise + mu + logvar
            ↓ GatedFusion(time, clean_sem)  → fused_clean [B, P, d]
            ↓ GatedFusion(time, noise)      → fused_residual [B, P, d]
        H_sem_raw = fused_clean + fused_residual
            ↓ ReZero 穿透保底
        H_sem = time_feat + gate_alpha × (H_sem_raw − time_feat)

    ReZero 约束:
        gate_alpha 初始化为 0 → Epoch 0 完全穿透，原始物理特征无损保留
        随训练推进，alpha 逐渐激活，SPA 贡献逐渐增大

    损失返回:
        kl_loss  = -0.5 × mean(1 + logvar - mu² - exp(logvar))
        rec_loss = MSE(reconstructed, aligned.detach())
        → 由外部加权叠加到 CE loss
    """

    def __init__(
        self,
        d_model:    int,
        latent_dim: int = 64,
        hidden_dim: int = 256,
        use_vae: bool = True,
        use_residual_branch: bool = True,
        use_rezero: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.use_vae = use_vae
        self.use_residual_branch = use_residual_branch
        self.use_rezero = use_rezero

        # ① 跨模态注意力：Q=time_feat, K/V=S_proto
        self.cross_attn = CrossModalAttention(d_model)

        # ② VAE：语义分解 → clean_sem + residual
        self.vae = VAE(d_model, latent_dim=latent_dim, hidden_dim=hidden_dim)

        # ③ 门控融合 × 2（clean 分支 + residual 分支，参数独立）
        self.gated_fusion_clean    = GatedFusion(d_model)
        self.gated_fusion_residual = GatedFusion(d_model)

        # ④ ReZero 穿透保底：gate_alpha = 0 初始化
        #    H_sem = time_feat + gate_alpha * (H_sem_raw - time_feat)
        self.gate_alpha = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        time_feat: torch.Tensor,   # [B, P, d]
        S_proto:   torch.Tensor,   # [K_total, d]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            time_feat: [B, P, d_model] — patch-level 时序特征（通道均值后）
            S_proto  : [K_total, d_model] — 融合后的语义原型

        Returns:
            H_sem   : [B, P, d_model] — 语义增强后的时序特征（ReZero 输出）
            kl_loss : scalar          — KL 散度损失
            rec_loss: scalar          — VAE 重建损失
        """
        # ── Step 1: CrossModalAttention ─────────────────────────────
        # Q=time_feat 查询 K/V=S_proto，提取语义对齐特征
        aligned = self.cross_attn(time_feat, S_proto)  # [B, P, d]

        # ── Step 2: VAE 语义分解 ──────────────────────────────────
        # aligned → clean_sem（稳定的通用语义）+ noise（任务特异残差）
        zero_loss = time_feat.new_zeros(())
        if self.use_vae:
            noise, reconstructed, mu, logvar = self.vae(aligned)  # 均为 [B, P, ...]
            clean_sem    = reconstructed  # [B, P, d]
            residual_sem = noise          # [B, P, d]

        # ── Step 3: 损失计算 ────────────────────────────────────────
        # KL 散度：约束 VAE 隐空间逼近标准正态分布
            kl_loss  = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
        # 重建损失：MSE(reconstructed, aligned.detach())
        # 用 detach() 防止梯度绕过 CrossModalAttention 反传
            rec_loss = F.mse_loss(reconstructed, aligned.detach())
        else:
            clean_sem = aligned
            residual_sem = None
            kl_loss = zero_loss
            rec_loss = zero_loss

        # ── Step 4: 双分支门控融合 ────────────────────────────────
        # clean 分支：保留通用语义（如趋势、量级等）
        fused_clean    = self.gated_fusion_clean(time_feat, clean_sem)    # [B, P, d]
        # residual 分支：保留任务特异信息（VAE 未能压缩的独特信号）
        if self.use_vae and self.use_residual_branch:
            fused_residual = self.gated_fusion_residual(time_feat, residual_sem)  # [B, P, d]
            H_sem_raw = fused_clean + fused_residual  # [B, P, d]
        else:
            H_sem_raw = fused_clean

        # ── Step 5: ReZero 穿透保底 ──────────────────────────────
        # H_sem = time_feat + alpha * (H_sem_raw - time_feat)
        # alpha 初始=0 → 原始物理特征 100% 穿透，训练早期完全稳定
        if self.use_rezero:
            H_sem = time_feat + self.gate_alpha * (H_sem_raw - time_feat)   # [B, P, d]
        else:
            H_sem = H_sem_raw

        return H_sem, kl_loss, rec_loss
