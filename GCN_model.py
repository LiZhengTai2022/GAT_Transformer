import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, global_mean_pool, global_max_pool 
from torch.nn import TransformerEncoder, TransformerEncoderLayer
import numpy as np
import math

# ==========================================
# 1. 改进的位置编码 (保持不变)
# ==========================================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout, max_len=5000, batch_first=True):
        super(PositionalEncoding, self).__init__()
        # 保持 PositionalEncoding 的 Dropout 降到 0.1 (用于稳定性)
        self.dropout = nn.Dropout(p=0.1) 
        self.batch_first = batch_first
        pe = torch.zeros(1, max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        if self.batch_first:
            seq_len = x.size(1)
            x = x + self.pe[:, :seq_len, :].to(x.dtype)
        else:
            seq_len = x.size(0)
            x = x + self.pe[0, :seq_len, :].unsqueeze(1).to(x.dtype)
        return self.dropout(x)

# ==========================================
# 2. 注意力池化层 (保持不变)
# ==========================================
class AttentionPooling(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(in_dim, in_dim // 2),
            nn.Tanh(),
            nn.Linear(in_dim // 2, 1)
        )

    def forward(self, x, mask=None):
        scores = self.attention(x).squeeze(-1) 
        
        if mask is not None:
            NEG_INF = -1e4
            neg_inf_tensor = torch.tensor(NEG_INF, device=scores.device, dtype=scores.dtype)
            scores = scores.masked_fill(mask, neg_inf_tensor)
            
        weights = F.softmax(scores, dim=-1).unsqueeze(-1) 
        out = torch.sum(x * weights, dim=1)
        return out

# ==========================================
# 3. 增强特征主模型 (ModifiedModel)
# ==========================================
class ModifiedModel(torch.nn.Module):
    def __init__(self, num_node_features, num_protein_features, model_dim, num_heads, dropout, output_dim):
        super(ModifiedModel, self).__init__()

        self.model_dim = model_dim
        GAT_HEADS = 4
        GAT_DROPOUT = 0.1 
        
        # 药物特征维度 = model_dim
        # 蛋白质特征维度 = model_dim
        # 增强的药物 Query/Pooled 维度 = 2 * model_dim

        # ---------------------------------------------------
        # A. 分子分支 (GATv2) - 结构简化保持
        # ---------------------------------------------------
        self.conv1 = GATv2Conv(num_node_features, model_dim, heads=GAT_HEADS, concat=True, dropout=GAT_DROPOUT)
        self.conv2 = GATv2Conv(model_dim * GAT_HEADS, model_dim, heads=GAT_HEADS, concat=True, dropout=GAT_DROPOUT)
        self.conv3 = GATv2Conv(model_dim * GAT_HEADS, model_dim, heads=1, concat=False, dropout=GAT_DROPOUT)
        
        self.bn1 = nn.BatchNorm1d(model_dim * GAT_HEADS)
        self.bn2 = nn.BatchNorm1d(model_dim * GAT_HEADS)
        
        # ---------------------------------------------------
        # B. 蛋白质分支 (Transformer) - 结构简化保持
        # ---------------------------------------------------
        self.embedding = nn.Embedding(num_protein_features, model_dim)
        self.pos_encoder = PositionalEncoding(model_dim, dropout, max_len=1024, batch_first=True)
        
        encoder_layer = TransformerEncoderLayer(
            d_model=model_dim, 
            nhead=num_heads, 
            dim_feedforward=model_dim*6, 
            dropout=dropout,
            activation='gelu', 
            batch_first=True,
            norm_first=True 
        )
        # 保持 2 层 Transformer
        self.transformer = TransformerEncoder(encoder_layer, num_layers=2) 
        
        self.prot_pool = AttentionPooling(model_dim)

        # ---------------------------------------------------
        # C. 融合层 (Cross Attention) - 维度增强
        # ---------------------------------------------------
        # 核心修改 1: Cross Attention 的 embed_dim 必须匹配药物 Query 的维度 (2 * model_dim)
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=model_dim * 2, # Query 维度
            num_heads=num_heads, 
            batch_first=True
        )
        # 核心修改 2: LayerNorm 的维度匹配 2 * model_dim
        self.norm_fusion = nn.LayerNorm(model_dim * 2) 
        
        # 核心修改 3: Interaction MLP 的输入/输出维度匹配 2 * model_dim
        self.interaction_mlp = nn.Sequential(
            nn.Linear(model_dim * 2, model_dim * 4), # 输入: 2*dim
            nn.GELU(),
            nn.Linear(model_dim * 4, model_dim * 2), # 输出: 2*dim
            nn.Dropout(dropout) 
        )

        # ---------------------------------------------------
        # D. 输出层 - 维度调整
        # ---------------------------------------------------
        # 最终拼接维度: 药物池化 (2*dim) + 蛋白质全局 (dim) + 交互特征 (2*dim) = 5 * model_dim
        self.final_mlp = nn.Sequential(
            nn.Linear(model_dim * 5, model_dim * 4), 
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(model_dim * 4, model_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(model_dim * 2, output_dim)
        )
        
        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, data_comp, data_seq):
        # ==================== 1. Compound Path ====================
        x, edge_index, batch = data_comp.x, data_comp.edge_index, data_comp.batch
        
        # GAT Layers (输出 x_atom 维度: model_dim)
        x1 = F.elu(self.bn1(self.conv1(x, edge_index)))
        x2 = F.elu(self.bn2(self.conv2(x1, edge_index)))
        # 移除残差连接 x2 = x2 + F.pad(x1, ...)
        x_atom = F.elu(self.conv3(x2, edge_index)) 
        
        # 药物特征池化 (维度: 2 * model_dim)
        x_comp_pooled = torch.cat([global_mean_pool(x_atom, batch), global_max_pool(x_atom, batch)], dim=1)
        
        # 核心修改 4: 增强 Query 特征 (维度: 2 * model_dim)
        x_comp_feature = x_comp_pooled 

        # ==================== 2. Protein Path ====================
        padding_mask = (data_seq == 0) 
        
        x_seq = self.embedding(data_seq)
        x_seq = self.pos_encoder(x_seq)
        
        x_seq_enc = self.transformer(x_seq, src_key_padding_mask=padding_mask) # (batch, seq, model_dim)
        
        x_prot_global = self.prot_pool(x_seq_enc, mask=padding_mask) # (batch, model_dim)


        # ==================== 3. Interaction Fusion ====================
        
        # Query (药物) 维度: 2 * model_dim
        query = x_comp_feature.unsqueeze(1) 
        
        # Key/Value (蛋白质) 维度: model_dim
        key_value = x_seq_enc 
        
        # 核心修改 5: 复制 Key/Value 维度以匹配 Query (2 * model_dim)
        key_value_expanded = torch.cat([key_value, key_value], dim=-1) 

        attn_out, _ = self.cross_attention(
            query, 
            key_value_expanded, 
            key_value_expanded, 
            key_padding_mask=padding_mask
        )
        attn_out = attn_out.squeeze(1) # (batch, 2 * model_dim)
        
        # Residual Connection + Norm (维度: 2 * model_dim)
        x_interaction_raw = self.norm_fusion(x_comp_feature + attn_out)
        
        x_interaction = self.interaction_mlp(x_interaction_raw) # (batch, 2 * model_dim)


        # ==================== 4. Final Prediction ====================
        # 拼接：[药物池化(2*dim), 蛋白质全局(dim), 交互特征(2*dim)] -> (batch, 5*dim)
        final_vec = torch.cat([x_comp_pooled, x_prot_global, x_interaction], dim=-1) 
        
        x = self.final_mlp(final_vec)
        
        return x