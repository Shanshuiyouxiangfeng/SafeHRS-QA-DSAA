#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
TimeLanguageModel_QGTE_SPA.py
==============================
Time Language Model with QGTE + SPA (Semantic Prototype Aligner)

在 TLM_QGTE 基础上，新增语义原型对齐分支（SPA），
同时修复原 TLM_QGTE_DSAA 中遗漏的两处结构问题：
  ✅ Fix 1：补全 QGTE 的 Variable Gate（通过新增 forward_from_encoded 方法实现）
  ✅ Fix 2：补全"广播相加 → enhanced_memory"步骤，保留全通道信息

完整信号流:
─────────────────────────────────────────────────────
  ts_values [B, L, V]
    ↓ ts_encoder（冻结）→ .logits → [B, V, P, d_ts]
    ↓ ts_project（Linear 512→896）
  H_raw [B, V, P, d_it]
    ↓ qgte._encode_memory(stage)
  H_T [B, V, P, d_it]    ← PS-Embedding（位置编码 + PhysicsID + TopologyVar）

  ┌─── SPA 分支 ──────────────────────────────────────┐
  │  time_feat = H_T.mean(dim=1)   [B, P, d_it]      │
  │  S_proto = PrototypeFusion(                        │
  │       GlobalProto(),           [K_g, d_it]        │
  │       DomainProto(),           [K_d, d_it]        │
  │  )                             [K_g+K_d, d_it]    │
  │    ↓ SemanticPrototypeAligner(time_feat, S_proto)  │
  │  H_sem [B, P, d_it]  + kl_loss + rec_loss         │
  └────────────────────────────────────────────────────┘

  enhanced_memory = H_T + H_sem.unsqueeze(1)   [B, V, P, d_it]  ← Fix 2：广播相加

    ↓ qgte.forward_from_encoded(H_q, enhanced_memory)   ← Fix 1：Variable Gate 内置
      ① Variable Gate（问题引导通道软过滤）
      ② Flatten → [B, V*P, d_it]
      ③ Q_conditioned = Q_learn + q_attn(Q, H_q)
      ④ H_fusion = Q_conditioned + ts_attn(Qc, mem_flat)
      ⑤ FFN + norm_out
  [B, prefix_num, d_it]
    ↓ fusion_project
  [B, prefix_num, d_llm]
    ↓ merge_input_ids_with_ts_features
    ↓ LLM（冻结）→ 答案

Loss = L_CE + λ_kl × L_kl + λ_rec × L_rec

使用方式（train_sft.py 中替换导入）:
    from models.TimeLanguageModel_QGTE_SPA import TLMConfig, TLM_QGTE_SPA as TLM

    # 构建模型后立即调用（初始化 PCA 和领域词 buffer）:
    model = TLM(config, ts_config=args)
    model.initialize_prototypes()
─────────────────────────────────────────────────────
"""

import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    PreTrainedModel, PretrainedConfig,
    AutoTokenizer, AutoModelForCausalLM, GenerationMixin,
)
from transformers.modeling_outputs import CausalLMOutputWithPast
from safetensors.torch import load_file

from models.TimeSeriesEncoder import Model
from models.QGTE import QGTEFormer, QGTEFormerV2
from models.SPA_Module import (
    GlobalSemanticPrototype,
    DomainSemanticPrototype,
    PrototypeFusion,
    SemanticPrototypeAligner,
)
from accelerate import Accelerator

accelerator = Accelerator()


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

class TLMConfig(PretrainedConfig):
    """
    TLM_QGTE_SPA 配置类。

    在 TLMConfig 基础上新增 SPA 相关超参数:
        spa_k_global   : 全局语义质心数量（SVD 提取，冻结）
        spa_latent_dim : VAE 隐空间维度
        spa_hidden_dim : VAE encoder/decoder 中间层维度
        kl_weight      : KL 散度损失权重 λ_kl
        rec_weight     : VAE 重建损失权重 λ_rec
    """
    model_type = "vlm_model"

    def __init__(
        self,
        llm_model_path: str   = 'LLM/Qwen2.5-0.5B-Instruct',
        freeze_ts_model: bool = True,
        ts_pad_num: int       = 25,
        spa_k_global: int     = 64,
        spa_latent_dim: int   = 64,
        spa_hidden_dim: int   = 256,
        kl_weight: float      = 0.01,
        rec_weight: float     = 0.1,
        use_spa: bool = True,
        use_global_proto: bool = True,
        use_domain_proto: bool = True,
        use_spa_vae: bool = True,
        use_spa_residual_branch: bool = True,
        use_spa_rezero: bool = True,
        **kwargs,
    ):
        self.llm_model_path  = llm_model_path
        self.freeze_ts_model = freeze_ts_model
        self.ts_pad_num      = ts_pad_num
        self.spa_k_global    = spa_k_global
        self.spa_latent_dim  = spa_latent_dim
        self.spa_hidden_dim  = spa_hidden_dim
        self.kl_weight       = kl_weight
        self.rec_weight      = rec_weight
        self.use_spa = use_spa
        self.use_global_proto = use_global_proto
        self.use_domain_proto = use_domain_proto
        self.use_spa_vae = use_spa_vae
        self.use_spa_residual_branch = use_spa_residual_branch
        self.use_spa_rezero = use_spa_rezero
        try:
            from transformers import AutoConfig
            llm_config = AutoConfig.from_pretrained(llm_model_path)
            self.num_hidden_layers = llm_config.num_hidden_layers
        except Exception:
            self.num_hidden_layers = 24
        super().__init__(**kwargs)


class MeanPoolMLPBridge(nn.Module):
    """Question-agnostic replacement for the QGTE extraction bridge."""

    def __init__(self, d_model: int, prefix_num: int, dropout: float):
        super().__init__()
        self.prefix_num = prefix_num
        self.norm = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, memory: torch.Tensor) -> torch.Tensor:
        pooled = memory.mean(dim=1)
        resized = F.interpolate(
            pooled.transpose(1, 2),
            size=self.prefix_num,
            mode="linear",
            align_corners=False,
        ).transpose(1, 2)
        return resized + self.mlp(self.norm(resized))


# ─────────────────────────────────────────────────────────────────────────────
# TLM_QGTE_SPA
# ─────────────────────────────────────────────────────────────────────────────

class TLM_QGTE_SPA(PreTrainedModel, GenerationMixin):
    """
    Time Language Model with QGTE + Semantic Prototype Aligner (SPA)。

    核心改动（相比 TLM_QGTE）:
      1. 新增 GlobalSemanticPrototype（PCA 冻结，零参数）
      2. 新增 DomainSemanticPrototype（领域词 buffer + 可训残差）
      3. 新增 PrototypeFusion（concat + LayerNorm）
      4. 新增 SemanticPrototypeAligner（CrossAttn → VAE → GatedFusion×2 → ReZero）
      5. 使用 qgte.forward_from_encoded（补全 Variable Gate，Fix 1）
      6. enhanced_memory = H_T + H_sem.unsqueeze(1)（广播相加，Fix 2）
      7. 训练损失加入 KL + Rec 项

    initialize_prototypes() 必须在构建后、训练前调用，
    完成 GlobalSemanticPrototype 的 PCA 计算和 DomainSemanticPrototype 的词表查找。
    """
    config_class = TLMConfig

    # ── from_pretrained ──────────────────────────────────────────────────────
    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, config=None, **kwargs):
        if not os.path.exists(pretrained_model_name_or_path):
            raise ValueError(f"Checkpoint path does not exist: {pretrained_model_name_or_path}")

        config_path = os.path.join(pretrained_model_name_or_path, "config.json")
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                config_dict = json.load(f)
            if config is None:
                config = TLMConfig(**config_dict)
        else:
            if config is None:
                config = TLMConfig()

        model = cls(config, **kwargs)

        model_path = os.path.join(pretrained_model_name_or_path, "pytorch_model.bin")
        if not os.path.exists(model_path):
            model_path = os.path.join(pretrained_model_name_or_path, "model.safetensors")

        state_dict = None
        if os.path.exists(model_path):
            if accelerator.is_main_process:
                print(f"Loading model weights from: {model_path}")
            if model_path.endswith('.safetensors'):
                state_dict = load_file(model_path)
            else:
                state_dict = torch.load(model_path, map_location='cpu')
        else:
            all_files = os.listdir(pretrained_model_name_or_path)
            safetensors_files = sorted(
                [f for f in all_files if f.startswith('model-') and f.endswith('.safetensors')]
            )
            if safetensors_files:
                if accelerator.is_main_process:
                    print(f"Loading split safetensors from: {pretrained_model_name_or_path}")
                state_dict = {}
                for fname in safetensors_files:
                    state_dict.update(load_file(os.path.join(pretrained_model_name_or_path, fname)))
                if accelerator.is_main_process:
                    print(f"Successfully loaded {len(safetensors_files)} split safetensors files.")

        if state_dict is not None:
            llm_weights   = {k: v for k, v in state_dict.items() if k.startswith('llm_model.')}
            other_weights = {k: v for k, v in state_dict.items() if not k.startswith('llm_model.')}
            if accelerator.is_main_process:
                print(f"Found {len(llm_weights)} LLM weights (will be ignored)")
                print(f"Found {len(other_weights)} non-LLM weights (will be loaded)")
            missing_keys, unexpected_keys = model.load_state_dict(other_weights, strict=False)
            llm_missing     = [k for k in missing_keys if k.startswith('llm_model.')]
            non_llm_missing = [k for k in missing_keys if not k.startswith('llm_model.')]
            if llm_missing and accelerator.is_main_process:
                print(f"LLM missing keys (ignored): {len(llm_missing)} keys")
            if non_llm_missing and accelerator.is_main_process:
                print(f"Non-LLM missing keys: {non_llm_missing}")
            if unexpected_keys and accelerator.is_main_process:
                print(f"Unexpected keys: {unexpected_keys}")

            if model.use_spa and model.use_spa_vae:
                expected_vae_keys = {
                    key for key in model.state_dict() if key.startswith('spa.vae.')
                }
                missing_vae_keys = sorted(expected_vae_keys.difference(other_weights))
                if missing_vae_keys:
                    raise RuntimeError(
                        "Checkpoint is missing trained SPA VAE weights: "
                        f"{missing_vae_keys}"
                    )

            required_proto_keys = set()
            if model.use_spa and model.use_global_proto:
                required_proto_keys.add('global_proto.S_global')
            if model.use_spa and model.use_domain_proto:
                required_proto_keys.add('domain_proto.domain_base')
            model._proto_initialized = required_proto_keys.issubset(other_weights)
        else:
            if accelerator.is_main_process:
                print(f"Warning: No model weights found at {model_path}.")

        return model

    # ── __init__ ──────────────────────────────────────────────────────────────
    def __init__(self, config, ts_config=None):
        super().__init__(config)
        self.config     = config
        self.kl_weight  = getattr(config, 'kl_weight',  0.01)
        self.rec_weight = getattr(config, 'rec_weight', 0.1)
        self.use_spa = getattr(config, 'use_spa', True)
        self.use_global_proto = getattr(config, 'use_global_proto', True)
        self.use_domain_proto = getattr(config, 'use_domain_proto', True)
        self.use_spa_vae = getattr(config, 'use_spa_vae', True)
        self.use_spa_residual_branch = getattr(config, 'use_spa_residual_branch', True)
        self.use_spa_rezero = getattr(config, 'use_spa_rezero', True)

        # ── DefaultTSConfig ───────────────────────────────────────────
        if ts_config is None:
            class DefaultTSConfig:
                def __init__(self):
                    self.model      = 'TimeSeriesEncoder'
                    self.d_model    = 512
                    self.n_heads    = 8
                    self.e_layers   = 4
                    self.patch_len  = 60
                    self.stride     = 60
                    self.input_len  = 600
                    self.dropout    = 0.1
                    self.it_d_model = 896
                    self.it_n_heads = 16
                    self.it_layers  = 2
                    self.it_dropout = 0.1
                    self.prefix_num = 25
            ts_config = DefaultTSConfig()

        self.ts_config = ts_config
        self.use_qgte = getattr(ts_config, 'use_qgte', True)

        # 统一 ts_pad_num / prefix_num
        if hasattr(self.ts_config, 'ts_pad_num') and not hasattr(self.ts_config, 'prefix_num'):
            setattr(self.ts_config, 'prefix_num', self.ts_config.ts_pad_num)
        elif hasattr(self.ts_config, 'prefix_num') and not hasattr(self.ts_config, 'ts_pad_num'):
            setattr(self.ts_config, 'ts_pad_num', self.ts_config.prefix_num)

        # ── LLM（冻结） ───────────────────────────────────────────────
        try:
            self.llm_model = AutoModelForCausalLM.from_pretrained(self.config.llm_model_path)
            self.tokenizer = AutoTokenizer.from_pretrained(self.config.llm_model_path)
            if accelerator.is_main_process:
                print(f"✅ Loaded LLM model from: {self.config.llm_model_path}")
        except Exception as e:
            if accelerator.is_main_process:
                print(f"❌ Failed to load LLM model from {self.config.llm_model_path}: {e}")
            raise e

        if self.llm_model is not None:
            self.llm_model.config.pad_token_id = self.tokenizer.pad_token_id

        ts_config.llm_d_model = self.llm_model.config.hidden_size
        d_it = ts_config.it_d_model  # 中间维度，如 896

        # ── TS Encoder（冻结） ──────────────────────────────────────
        self.ts_encoder = Model(ts_config)

        load_path = getattr(ts_config, 'load_ts_encoder', None)
        if load_path and os.path.exists(load_path):
            if accelerator.is_main_process:
                from utils.log_util import adaptive_print
                adaptive_print(f"📥 Loading pre-trained TimeSeries Encoder from: {load_path}")
            try:
                if load_path.endswith('.safetensors'):
                    ts_state_dict = load_file(load_path)
                else:
                    ts_state_dict = torch.load(load_path, map_location='cpu')
                new_state_dict = {
                    (k[6:] if k.startswith('model.') else k): v
                    for k, v in ts_state_dict.items()
                }
                msg = self.ts_encoder.load_state_dict(new_state_dict, strict=False)
                if accelerator.is_main_process:
                    adaptive_print(
                        f"✅ TS Encoder loaded. "
                        f"Missing: {len(msg.missing_keys)}, "
                        f"Unexpected: {len(msg.unexpected_keys)}"
                    )
            except Exception as e:
                if accelerator.is_main_process:
                    from utils.log_util import adaptive_print
                    adaptive_print(f"❌ Failed to load TS Encoder: {e}")
        elif load_path:
            if accelerator.is_main_process:
                from utils.log_util import adaptive_print
                adaptive_print(
                    f"⚠️ Warning: TS Encoder load path '{load_path}' does not exist. "
                    f"Using random initialization."
                )

        # ── 投影层（与 TLM_QGTE 完全相同） ────────────────────────
        self.ts_project     = nn.Linear(ts_config.d_model,     d_it)
        self.query_project  = nn.Linear(ts_config.llm_d_model, d_it)
        self.fusion_project = nn.Linear(d_it, ts_config.llm_d_model)

        # # ── QGTE（含 forward_from_encoded，Fix 1 + Fix 2 的执行者） ─
        # self.qgte = QGTEFormer(ts_config)
        # 若 ts_config 设置 use_qgte_v2=True，则使用多层堆叠的增强版
        _use_v2 = getattr(ts_config, 'use_qgte_v2', True)  # 默认启用 V2
        if _use_v2:
            self.qgte = QGTEFormerV2(ts_config)
            if accelerator.is_main_process:
                print("✅ Using QGTEFormerV2 (multi-layer stacked, pre-norm, DropPath)")
        else:
            self.qgte = QGTEFormer(ts_config)
            if accelerator.is_main_process:
                print("ℹ️  Using QGTEFormer V1")

        self.qgte_bridge = None
        if not self.use_qgte:
            self.qgte_bridge = MeanPoolMLPBridge(
                d_model=d_it,
                prefix_num=ts_config.prefix_num,
                dropout=getattr(ts_config, 'it_dropout', 0.1),
            )
            if accelerator.is_main_process:
                print("🧪 QGTE ablation enabled: MeanPool-Resize-MLP bridge")


        # ── SPA 模块（新增）─────────────────────────────────────────
        #  ① 全局语义质心（PCA 冻结，Frozen Base Manifold）
        self.global_proto = GlobalSemanticPrototype(
            d_model  = d_it,
            k_global = getattr(config, 'spa_k_global', 64),
        )
        #  ② 领域词锚点（可训残差，Trainable Specialist Anchor）
        self.domain_proto = DomainSemanticPrototype(d_model=d_it)

        #  ③ 原型融合（Token-level Concat + LayerNorm）
        self.proto_fusion = PrototypeFusion(d_model=d_it)

        #  ④ 语义原型对齐器（CrossAttn → VAE → GatedFusion×2 → ReZero）
        self.spa = SemanticPrototypeAligner(
            d_model    = d_it,
            latent_dim = getattr(config, 'spa_latent_dim', 64),
            hidden_dim = getattr(config, 'spa_hidden_dim', 256),
            use_vae = self.use_spa_vae,
            use_residual_branch = self.use_spa_residual_branch,
            use_rezero = self.use_spa_rezero,
        )

        # 标记原型是否已初始化（PCA + 词表查找）
        self._proto_initialized = False

        self._freeze_layers()
        if accelerator.is_main_process:
            print(
                "SPA ablation switches: "
                f"use_spa={self.use_spa}, "
                f"use_global_proto={self.use_global_proto}, "
                f"use_domain_proto={self.use_domain_proto}, "
                f"use_spa_vae={self.use_spa_vae}, "
                f"use_spa_residual_branch={self.use_spa_residual_branch}, "
                f"use_spa_rezero={self.use_spa_rezero}"
            )
            print(
                "QGTE ablation switches: "
                f"use_qgte={self.use_qgte}, "
                f"use_question_guidance={getattr(ts_config, 'use_question_guidance', True)}, "
                f"use_variable_gate={getattr(ts_config, 'use_variable_gate', True)}, "
                f"use_query_self_attention={getattr(ts_config, 'use_query_self_attention', True)}"
            )

    # ── initialize_prototypes（必须在训练前调用） ─────────────────────────────
    def initialize_prototypes(self) -> None:
        """
        初始化语义原型（PCA + 领域词词表查找）。

        调用时机:
            在 Exp_Instruct._build_model() 或训练脚本中，
            model 构建完成后、移到 GPU 之前或之后均可调用。

        内部操作:
            1. GlobalSemanticPrototype.initialize_from_llm():
               对冻结 LLM 词表 [V, d] 做截断 PCA，提取 K_g=64 个主方向 → frozen buffer
            2. DomainSemanticPrototype.initialize_from_llm():
               tokenize(HRS_DOMAIN_WORDS) → mean-pool → frozen buffer [K_d, d]
        """
        if self._proto_initialized:
            return
        if not self.use_spa or (not self.use_global_proto and not self.use_domain_proto):
            self._proto_initialized = True
            if accelerator.is_main_process:
                print("SPA prototypes skipped by ablation switches.")
            return

        with torch.no_grad():
            word_weight = self.llm_model.get_input_embeddings().weight  # [V, d_llm]

        if accelerator.is_main_process:
            print("🔧 Initializing SPA prototypes...")

        # ① 全局原型：PCA 截断提取
        if self.use_global_proto:
            self.global_proto.initialize_from_llm(word_weight)
        if self.use_global_proto and accelerator.is_main_process:
            print(f"  ✅ GlobalSemanticPrototype initialized: K_g={self.global_proto.K_g}")

        # ② 领域原型：离线词表查找 + mean-pool
        if self.use_domain_proto:
            self.domain_proto.initialize_from_llm(word_weight, self.tokenizer)
        if self.use_domain_proto and accelerator.is_main_process:
            print(f"  ✅ DomainSemanticPrototype initialized: K_d={self.domain_proto.K_d}")

        self._proto_initialized = True

    # ── _encode_features（核心特征提取流程）─────────────────────────────────
    def _encode_features(
        self,
        ts_values:  torch.Tensor,   # [B, L, V]
        query_ids:  torch.Tensor,   # [B, N_q]
        stage,
    ):
        """
        完整的特征提取与对齐流程（修复了原 DSAA 版本的两处结构问题）。

        信号流:
            ts_values → ts_encoder → ts_project       [B, V, P, d_it]
            → qgte._encode_memory(stage)               [B, V, P, d_it]   PS-Embedding
            → H_T.mean(dim=1)                          [B, P, d_it]      通道均值
            → SPA(time_feat, S_proto)                  [B, P, d_it]      语义对齐
            → enhanced_memory = H_T + H_sem.unsq(1)   [B, V, P, d_it]   广播相加 Fix2
            → qgte.forward_from_encoded(H_q, enh_mem)  [B, prefix, d_it] Variable Gate Fix1
            → fusion_project                            [B, prefix, d_llm]

        Returns:
            it_embeds_fused: [B, prefix_num, d_llm]
            kl_loss        : scalar
            rec_loss       : scalar
        """
        # 确保原型已初始化（懒加载安全路径：必须在 CPU 上完成 PCA，避免多进程 GPU 并发 SIGSEGV）
        if not self._proto_initialized:
            # 临时把词表权重拉到 CPU 上初始化，初始化完成后 buffer 会随模型自动迁移
            _orig_device = next(self.parameters()).device
            if _orig_device.type != 'cpu':
                self.cpu()
            self.initialize_prototypes()
            self.to(_orig_device)

        # ── [Stage 0] 前置编码 ─────────────────────────────────────
        # ts_values [B, L, V] → [B, V, P, d_ts=512] → [B, V, P, d_it=896]
        ts_embeds = self.ts_project(
            self.ts_encoder(ts_values).logits
        )  # [B, V, P, d_it]

        # query_ids [B, N_q] → [B, N_q, d_llm] → [B, N_q, d_it]
        query_embeds_f = None
        if self.use_qgte:
            query_embeds = self.llm_model.get_input_embeddings()(query_ids)
            query_embeds_f = self.query_project(query_embeds)

        # ── [Stage 1] PS-Embedding（位置编码 + 物理身份嵌入 + 拓扑偏置） ──
        # 由 qgte._encode_memory 完整实现，与 TLM_QGTE 完全一致
        H_T = self.qgte._encode_memory(ts_embeds, stage)  # [B, V, P, d_it]

        # ── [Stage 2] 语义原型对齐（SPA 分支）──────────────────────
        zero_loss = H_T.new_zeros(())
        if self.use_spa and (self.use_global_proto or self.use_domain_proto):
            # 2-a: 获取融合语义原型 S_proto [K_g+K_d, d_it]
            S_global = self.global_proto() if self.use_global_proto else None
            S_domain = self.domain_proto() if self.use_domain_proto else None
            S_proto  = self.proto_fusion(S_global, S_domain)  # [K_total, d_it]

            # 2-b: 通道均值聚合（V 维度均值）
            time_feat = H_T.mean(dim=1)             # [B, P, d_it]

            # 2-c: SPA 对齐：CrossAttn → VAE → GatedFusion×2 → ReZero
            H_sem, kl_loss, rec_loss = self.spa(time_feat, S_proto)  # [B, P, d_it]
        else:
            kl_loss = zero_loss
            rec_loss = zero_loss

        # ▶ 将辅助损失存为实例属性，让外部 compute_loss 可以读取叠加
        # 注意：保留在计算图中（不 detach），梯度正常流动
        self._spa_kl_loss  = kl_loss
        self._spa_rec_loss = rec_loss

        # ── [Stage 3] 广播相加 → enhanced_memory（Fix 2）────────────
        # H_sem [B, P, d_it] 广播扩展并叠加到 H_T [B, V, P, d_it]
        # 保留全通道信息，QGTE Stage-2 的 K/V 仍为 [B, V*P, d_it]
        enhanced_memory = (
            H_T + H_sem.unsqueeze(1)
            if self.use_spa and (self.use_global_proto or self.use_domain_proto)
            else H_T
        )  # [B, V, P, d_it]

        # ── [Stage 4] 问题引导注意力（QGTE，Fix 1 Variable Gate 内置）─
        # forward_from_encoded 完整保留：
        #   ① Variable Gate（问题条件化通道软过滤）
        #   ② Flatten → [B, V*P, d_it]
        #   ③ Q_conditioned = Q_learn + q_attn(Q, H_q)
        #   ④ H_fusion = Q_conditioned + ts_attn(Qc, mem_flat)
        #   ⑤ FFN + norm_out
        if self.use_qgte:
            it_embeds = self.qgte.forward_from_encoded(
                query_embeds_f, enhanced_memory
            )
        else:
            it_embeds = self.qgte_bridge(enhanced_memory)

        # ── [Stage 5] 投影回 LLM 维度 ────────────────────────────────
        it_embeds_fused = self.fusion_project(it_embeds)  # [B, prefix_num, d_llm]

        return it_embeds_fused, kl_loss, rec_loss

    # ── _freeze_layers ────────────────────────────────────────────────────────
    def _freeze_layers(self):
        """冻结 LLM 主体 + TS Encoder（SPA 模块、QGTE、投影层均可训）"""
        if self.llm_model is not None:
            for param in self.llm_model.parameters():
                param.requires_grad = False
        if self.config.freeze_ts_model:
            for param in self.ts_encoder.parameters():
                param.requires_grad = False
        self._apply_qgte_ablation_freezing()
        self._apply_spa_ablation_freezing()

    def _freeze_module(self, module: nn.Module) -> None:
        for param in module.parameters():
            param.requires_grad = False

    def _apply_qgte_ablation_freezing(self) -> None:
        if self.use_qgte:
            return

        self.qgte.Q_learn.requires_grad = False
        for module in [
            self.qgte.blocks,
            self.qgte.norm_mem,
            self.qgte.norm_out,
            self.query_project,
        ]:
            self._freeze_module(module)

        if getattr(self.qgte, 'use_variable_gate', False):
            self._freeze_module(self.qgte.var_gate_attn)
            self._freeze_module(self.qgte.gate_mlp)

    def _apply_spa_ablation_freezing(self) -> None:
        if not self.use_spa or (not self.use_global_proto and not self.use_domain_proto):
            for module in [self.global_proto, self.domain_proto, self.proto_fusion, self.spa]:
                self._freeze_module(module)
            return

        if not self.use_domain_proto:
            self._freeze_module(self.domain_proto)

        if not self.use_spa_vae:
            self._freeze_module(self.spa.vae)
            self._freeze_module(self.spa.gated_fusion_residual)
        elif not self.use_spa_residual_branch:
            self._freeze_module(self.spa.gated_fusion_residual)

        if not self.use_spa_rezero:
            self.spa.gate_alpha.requires_grad = False

    def _setup_inference_mode(self):
        for param in self.parameters():
            param.requires_grad = False
        self.eval()
        if accelerator.is_main_process:
            print('🧊 Model set to inference mode - all parameters frozen')

    def eval(self):
        super().eval()
        for module in [
            self.llm_model, self.ts_encoder,
            self.qgte, self.spa,
            self.global_proto, self.domain_proto, self.proto_fusion,
            self.ts_project, self.query_project, self.fusion_project,
            self.qgte_bridge,
        ]:
            if module is not None:
                module.eval()

    # ── prepare_inputs_for_generation ────────────────────────────────────────
    def prepare_inputs_for_generation(
        self, input_ids, query_ids,
        past_key_values=None, attention_mask=None, **kwargs
    ):
        ts_values = kwargs.get("ts_values", None)
        stage     = kwargs.get("stage", None)

        if (input_ids is None or input_ids.numel() == 0
                or ts_values is None or ts_values.numel() == 0):
            return {
                "inputs_embeds": torch.empty(
                    0, self.llm_model.config.hidden_size, device=input_ids.device
                ),
                "attention_mask": attention_mask,
            }

        device = next(self.llm_model.parameters()).device
        input_ids      = input_ids.to(device)
        ts_values      = ts_values.to(device)
        attention_mask = attention_mask.to(device)

        # 推理时忽略 kl_loss / rec_loss
        it_embeds, _, _ = self._encode_features(ts_values, query_ids, stage)

        inputs_embeds = self.llm_model.get_input_embeddings()(input_ids)
        inputs_embeds = self.merge_input_ids_with_ts_features(
            it_embeds, inputs_embeds, input_ids
        )
        return {
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
        }

    # ── forward ──────────────────────────────────────────────────────────────
    def forward(
        self,
        input_ids      = None,
        query_ids      = None,
        ts_values      = None,
        inputs_embeds  = None,
        stage          = None,
        index          = None,
        attention_mask = None,
        past_key_values= None,
        labels         = None,
        **kwargs,
    ):
        """
        前向传播。

        Loss = L_CE + λ_kl × L_kl + λ_rec × L_rec

        Returns:
            CausalLMOutputWithPast(loss, logits, past_key_values)
        """
        kl_loss  = torch.tensor(0.0, device=self.device)
        rec_loss = torch.tensor(0.0, device=self.device)

        if inputs_embeds is None:
            # 完整特征提取（含 SPA + QGTE Fix 1/2）
            it_embeds, kl_loss, rec_loss = self._encode_features(
                ts_values, query_ids, stage
            )

            inputs_embeds = self.llm_model.get_input_embeddings()(input_ids)
            inputs_embeds = self.merge_input_ids_with_ts_features(
                it_embeds, inputs_embeds, input_ids
            )

        outputs = self.llm_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            use_cache=not self.training,
        )
        logits = outputs.logits

        # ── 损失计算（仅当有 labels 时）──────────────────────────────
        loss = None
        if labels is not None:
            # CE loss（自回归 next-token prediction）
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            ce_loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            # 加入 SPA 辅助损失
            loss = (
                ce_loss
                + self.kl_weight  * kl_loss.to(ce_loss.device)
                + self.rec_weight * rec_loss.to(ce_loss.device)
            )

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
        )

    # ── merge（与原 TLM 完全相同）────────────────────────────────────────────
    def merge_input_ids_with_ts_features(
        self,
        ts_features:   torch.Tensor,   # [B, prefix_num, d_llm]
        inputs_embeds: torch.Tensor,   # [B, seq_len, d_llm]
        input_ids:     torch.Tensor,   # [B, seq_len]
    ) -> torch.Tensor:
        """
        将时序特征 token 插入到 <|image_pad|> 占位符对应位置。
        """
        batch_size, seq_len, embed_dim = inputs_embeds.shape
        num_tss, num_ts_patches, embed_dim_ = ts_features.shape
        assert embed_dim == embed_dim_, "Embedding dimensions must match."

        pad_token_id = self.tokenizer('<|image_pad|>')['input_ids'][0]
        batch_indices, seq_indices = torch.where(input_ids == pad_token_id)

        if len(batch_indices) != num_tss * num_ts_patches:
            raise ValueError(
                f"Mismatch: found {len(batch_indices)} pad positions "
                f"but got {num_tss * num_ts_patches} ts_features."
            )

        ts_features_flat = ts_features.view(-1, embed_dim).to(
            dtype=inputs_embeds.dtype,
            device=inputs_embeds.device,
        )
        inputs_embeds = inputs_embeds.clone()
        inputs_embeds[batch_indices, seq_indices] = ts_features_flat
        return inputs_embeds
