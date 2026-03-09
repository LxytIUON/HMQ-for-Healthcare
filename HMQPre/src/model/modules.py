import torch
import math
import torch.nn as nn
import numpy as np
import torch.nn.functional as F

import einops
from einops import rearrange
from utils import get_indices, get_nonzero_values
from torch.nn.utils.rnn import pad_sequence



class Transformer(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_heads, num_layers):
        super(Transformer, self).__init__()

        self.embedding = nn.Embedding(input_dim, hidden_dim)
        self.positional_encoding = PositionalEncoding(hidden_dim)

        self.transformer_layers = nn.ModuleList([
            TransformerLayer(hidden_dim, num_heads)
            for _ in range(num_layers)
        ])

        self.fc = nn.Linear(hidden_dim, 64)

    def forward(self, x):
        # x = self.embedding(x)
        x = self.positional_encoding(x)

        for layer in self.transformer_layers:
            x = layer(x)

        x = self.fc(x)
        return F.log_softmax(x, dim=-1)

class PositionalEncoding(nn.Module):
    def __init__(self, hidden_dim, max_length=1000):
        super(PositionalEncoding, self).__init__()

        position = torch.arange(0, max_length).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, hidden_dim, 2) * (-math.log(10000.0) / hidden_dim))
        pe = torch.zeros(max_length, hidden_dim)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)

        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:x.size(0), :]
        return x

class TransformerLayer(nn.Module):
    def __init__(self, hidden_dim, num_heads, dropout=0.1):
        super(TransformerLayer, self).__init__()

        self.attention = MultiheadAttention(hidden_dim, num_heads)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(hidden_dim)

        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.ReLU(),
            nn.Linear(hidden_dim * 4, hidden_dim)
        )
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(self, x):
        residual = x

        x = self.attention(x)
        x = self.dropout1(x)
        x = self.norm1(residual + x)

        residual = x

        x = self.fc(x)
        x = self.dropout2(x)
        x = self.norm2(residual + x)

        return x

class MultiheadAttention(nn.Module):
    def __init__(self, hidden_dim, num_heads):
        super(MultiheadAttention, self).__init__()

        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.q_linear = nn.Linear(hidden_dim, hidden_dim)
        self.k_linear = nn.Linear(hidden_dim, hidden_dim)
        self.v_linear = nn.Linear(hidden_dim, hidden_dim)

        self.fc = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x):
        batch_size, seq_len, _ = x.size()

        q = self.q_linear(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_linear(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_linear(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attention_weights = F.softmax(scores, dim=-1)

        x = torch.matmul(attention_weights, v)
        x = x.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_dim)

        x = self.fc(x)

        return x

class Fastformer(nn.Module):
    def __init__(self, dim = 3, decode_dim = 16):
        super(Fastformer, self).__init__()
        # Generate weight for Wquery、Wkey and Wvalue
        self.to_qkv = nn.Linear(dim, decode_dim * 3, bias = False)
        self.weight_q = nn.Linear(dim, decode_dim, bias = False)
        self.weight_k = nn.Linear(dim, decode_dim, bias = False)
        self.weight_v = nn.Linear(dim, decode_dim, bias = False)
        self.weight_r = nn.Linear(decode_dim, decode_dim, bias = False)
        self.weight_alpha = nn.Parameter(torch.randn(decode_dim))
        self.weight_beta = nn.Parameter(torch.randn(decode_dim))
        self.scale_factor = decode_dim ** -0.5

    def forward(self, x, mask = None):
        query = self.weight_q(x)
        key = self.weight_k(x)
        value = self.weight_v(x)
        b, n, d = query.shape

        mask_value = -torch.finfo(x.dtype).max
        if mask is not None:
            if mask.dim() == 2 and mask.shape[1] != n:
                mask = torch.ones(b, n, dtype=torch.bool, device=x.device)
            elif mask.dim() != 2:
                mask = torch.ones(b, n, dtype=torch.bool, device=x.device)
            mask = mask.unsqueeze(-1)  # (b, n) -> (b, n, 1)
        else:
            mask = torch.ones(b, n, 1, dtype=torch.bool, device=x.device)

        # Caculate the global query
        alpha_weight = (torch.mul(query, self.weight_alpha) * self.scale_factor)
        alpha_weight = alpha_weight.masked_fill(~mask, mask_value)
        alpha_weight = torch.softmax(alpha_weight, dim = -1)
        global_query = query * alpha_weight
        global_query = torch.einsum('b n d -> b d', global_query)

        # Model the interaction between global query vector and the key vector
        repeat_global_query = einops.repeat(global_query, 'b d -> b copy d', copy = n)
        p = repeat_global_query * key
        beta_weight = (torch.mul(p, self.weight_beta) * self.scale_factor)
        beta_weight = beta_weight.masked_fill(~mask, mask_value)
        beta_weight = torch.softmax(beta_weight, dim = -1)
        global_key = p * beta_weight
        global_key = torch.einsum('b n d -> b d', global_key)

        # key-value
        key_value_interaction = torch.einsum('b j, b n j -> b n j', global_key, value)
        key_value_interaction_out = self.weight_r(key_value_interaction)
        result = key_value_interaction_out + query
        return result


# VQ====================
class DrugMSQ(nn.Module):
    """(Documentation)"""
    def __init__(self, patch_nums, Cq, Vq, using_znorm=True, beta=0.25, phi_kernel_size=3):
        super().__init__()
        self.scales = patch_nums
        self.K = len(self.scales)
        self.Cq = Cq
        self.Vq = Vq
        self.using_znorm = using_znorm
        self.beta = beta
        self.phi_kernel_size = phi_kernel_size

        self.in_proj = nn.Conv2d(1, Cq, kernel_size=1, bias=False)
        
        self.codebook = nn.Embedding(Vq, Cq)
        nn.init.normal_(self.codebook.weight, std=0.02)

        phi_kernel_size = getattr(self, 'phi_kernel_size', 3)
        phi_padding = phi_kernel_size // 2 if phi_kernel_size > 1 else 0
        self.phi = nn.ModuleList([
            nn.Conv2d(Cq, Cq, kernel_size=phi_kernel_size, padding=phi_padding, bias=True)
            for _ in range(self.K)
        ])

        self.out_proj = nn.Conv2d(Cq, 1, kernel_size=1, bias=False)

    def _quantize_at_scale(self, z_BChw, target_h, target_w):
        """(Documentation)"""
        B, C, H, W = z_BChw.shape
        
        z_downsampled = F.interpolate(z_BChw, size=(target_h, target_w), mode='area')
        z_NC = z_downsampled.permute(0, 2, 3, 1).reshape(-1, C)  # (B*h*w, C)

        if self.using_znorm:
            zN = F.normalize(z_NC, dim=-1)
            cb = F.normalize(self.codebook.weight, dim=1)
            idx = torch.argmax(zN @ cb.t(), dim=1)
        else:
            x2 = (z_NC * z_NC).sum(dim=1, keepdim=True)
            e2 = (self.codebook.weight * self.codebook.weight).sum(1)
            xe = z_NC @ self.codebook.weight.t()
            dist = x2 + e2.unsqueeze(0) - 2 * xe
            idx = torch.argmin(dist, dim=1)

        idx_Bhw = idx.view(B, target_h, target_w)

        h_low = self.codebook(idx_Bhw).permute(0, 3, 1, 2).contiguous()  # (B, C, h, w)

        if (target_h, target_w) == (H, W):
            h_upsampled = h_low
        else:
            h_upsampled = F.interpolate(h_low, size=(H, W), mode='bicubic', align_corners=False)

        return idx_Bhw, h_upsampled, h_low

    def encode(self, drug_matrix_BHW):
        """(Documentation)"""
        B, H, W = drug_matrix_BHW.shape
        
        f = self.in_proj(drug_matrix_BHW.unsqueeze(1))  # (B, Cq, H, W)
        
        token_maps = []
        quantized_features = []
        
        for k, scale in enumerate(self.scales):
            h_k, w_k = scale, scale
            
            idx_k, h_upsampled, h_low = self._quantize_at_scale(f, h_k, w_k)
            
            token_maps.append(idx_k)
            quantized_features.append(h_low)
            
            f = f - self.phi[k](h_upsampled)
        
        return token_maps, quantized_features

    def decode(self, token_maps):
        """(Documentation)"""
        B = token_maps[0].size(0)
        H, W = self.scales[-1], self.scales[-1]
        
        f_hat = None
        
        for k, idx_k in enumerate(token_maps):
            h_k = self.codebook(idx_k).permute(0, 3, 1, 2)  # (B, C, hk, wk)
            
            h_upsampled = F.interpolate(h_k, size=(H, W), mode='bicubic', align_corners=False)
            
            if f_hat is None:
                f_hat = self.phi[k](h_upsampled)
            else:
                f_hat = f_hat + self.phi[k](h_upsampled)
        
        reconstructed = self.out_proj(f_hat).squeeze(1)  # (B, H, W)
        
        return reconstructed

    def forward(self, drug_matrix_BHW, target_BHW=None):
        """(Documentation)"""
        if target_BHW is None:
            target_BHW = drug_matrix_BHW
        
        B, H, W = drug_matrix_BHW.shape
        
        token_maps, quantized_features = self.encode(drug_matrix_BHW)
        
        reconstructed = self.decode(token_maps)
        
        f_input = self.in_proj(drug_matrix_BHW.unsqueeze(1))  # (B, Cq, H, W)
        
        codebook_loss = 0.0
        commitment_loss = 0.0
        
        for k, (idx_k, h_low_k) in enumerate(zip(token_maps, quantized_features)):
            h_k, w_k = self.scales[k], self.scales[k]
            
            f_k = F.interpolate(f_input, size=(h_k, w_k), mode='area')
            
            codebook_loss += F.mse_loss(h_low_k, f_k.detach())
            
            commitment_loss += F.mse_loss(f_k, h_low_k.detach())
        
        codebook_loss = codebook_loss / self.K
        commitment_loss = commitment_loss / self.K
        
        vq_loss = codebook_loss + self.beta * commitment_loss
        
        recon_loss = F.mse_loss(reconstructed, target_BHW)
        
        losses = {
            "recon": recon_loss,
            "codebook": codebook_loss,
            "commit": self.beta * commitment_loss,
            "total": recon_loss + codebook_loss + self.beta * commitment_loss,
        }
        return reconstructed, losses

class DrugMSQ1D(nn.Module):
    """(Documentation)"""
    def __init__(
        self, 
        emb_dim, 
        Cq, 
        Vq, 
        using_znorm=True, 
        beta=0.25, 
        num_scales=4,
        dropout=0.1,
        use_layer_norm=True,
        residual_scale=0.5
    ):
        super().__init__()
        self.emb_dim = emb_dim
        self.Cq = Cq
        self.Vq = Vq
        self.using_znorm = using_znorm
        self.beta = beta
        self.num_scales = num_scales
        self.dropout_p = dropout
        self.use_layer_norm = use_layer_norm
        self.residual_scale = residual_scale
        
        self.scale_projs = nn.ModuleList([
            nn.Sequential(
                nn.Linear(emb_dim, Cq, bias=False),
                nn.LayerNorm(Cq) if use_layer_norm else nn.Identity(),
                nn.Dropout(dropout) if dropout > 0 else nn.Identity()
            )
            for _ in range(num_scales)
        ])
        
        self.coarse_proj = nn.Sequential(
            nn.Linear(emb_dim, Cq, bias=False),
            nn.LayerNorm(Cq) if use_layer_norm else nn.Identity(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        )
        
        self.codebook = nn.Embedding(Vq, Cq)
        nn.init.xavier_uniform_(self.codebook.weight)
        
        self.phi = nn.ModuleList([
            nn.Sequential(
                nn.Linear(Cq, emb_dim, bias=True),
                nn.LayerNorm(emb_dim) if use_layer_norm else nn.Identity(),
                nn.Dropout(dropout) if dropout > 0 else nn.Identity()
            )
            for _ in range(num_scales)
        ])
        
        self._init_weights()
    
    def _init_weights(self):
        """(Documentation)"""
        for module in self.scale_projs:
            for m in module:
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight, gain=0.5)
        for module in self.phi:
            for m in module:
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight, gain=0.5)
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0.0)
        if hasattr(self.coarse_proj, '__iter__'):
            for m in self.coarse_proj:
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight, gain=0.5)
    
    def _check_nan_inf(self, tensor, name="tensor"):
        """(Documentation)"""
        if torch.isnan(tensor).any():
            print(f"Warning: NaN detected in {name}, replacing with zeros")
            tensor = torch.where(torch.isnan(tensor), torch.zeros_like(tensor), tensor)
        if torch.isinf(tensor).any():
            print(f"Warning: Inf detected in {name}, clipping to [-10, 10]")
            tensor = torch.clamp(tensor, min=-10.0, max=10.0)
        return tensor
    
    def _quantize_vector(self, z_BCq):
        """(Documentation)"""
        z_BCq = self._check_nan_inf(z_BCq, "quantize_input")
        
        z_BCq = torch.clamp(z_BCq, min=-10.0, max=10.0)
        
        if self.using_znorm:
            zN = F.normalize(z_BCq, dim=-1, eps=1e-8)
            cb = F.normalize(self.codebook.weight, dim=1, eps=1e-8)
            similarity = zN @ cb.t()
            similarity = torch.clamp(similarity, min=-1.0, max=1.0)
            idx = torch.argmax(similarity, dim=1)
        else:
            x2 = (z_BCq * z_BCq).sum(dim=1, keepdim=True)  # (B, 1)
            e2 = (self.codebook.weight * self.codebook.weight).sum(1)  # (Vq,)
            xe = z_BCq @ self.codebook.weight.t()  # (B, Vq)
            dist = x2 + e2.unsqueeze(0) - 2 * xe
            dist = self._check_nan_inf(dist, "distance")
            idx = torch.argmin(dist, dim=1)
        
        h_quantized = self.codebook(idx)  # (B, Cq)
        return idx, h_quantized
    
    def encode(
        self, 
        drug_vector_BD, 
        coarse_prior_vector=None, 
        num_coarse_scales=2
    ):
        """(Documentation)"""
        B, D = drug_vector_BD.shape
        assert D == self.emb_dim, f"Expected emb_dim={self.emb_dim}, got {D}"
        
        f = drug_vector_BD.clone()
        
        f = self._check_nan_inf(f, "encode_input")
        
        token_maps = []
        quantized_features = []
        
        for k in range(self.num_scales):
            if coarse_prior_vector is not None and k < num_coarse_scales:
                source = coarse_prior_vector
                z_k = self.coarse_proj(source)  # (B, Cq)
            else:
                z_k = self.scale_projs[k](f)  # (B, Cq)
            
            idx_k, h_k = self._quantize_vector(z_k)
            
            token_maps.append(idx_k)
            quantized_features.append(h_k)
            
            f_recon = self.phi[k](h_k)  # (B, emb_dim)
            
            f_recon = torch.clamp(f_recon, min=-5.0, max=5.0)
            f_recon = self.residual_scale * f_recon
            
            f = f - f_recon
            
            f = self._check_nan_inf(f, f"residual_scale_{k}")
            f = torch.clamp(f, min=-10.0, max=10.0)
        
        return token_maps, quantized_features
    
    def decode(self, token_maps):
        """(Documentation)"""
        B = token_maps[0].size(0)
        f_hat = None
        
        for k, idx_k in enumerate(token_maps):
            h_k = self.codebook(idx_k)  # (B, Cq)
            scale_recon = self.phi[k](h_k)  # (B, emb_dim)
            
            scale_recon = self._check_nan_inf(scale_recon, f"decode_scale_{k}")
            scale_recon = torch.clamp(scale_recon, min=-5.0, max=5.0)
            
            scale_recon = self.residual_scale * scale_recon
            
            if f_hat is None:
                f_hat = scale_recon
            else:
                f_hat = f_hat + scale_recon
            
            f_hat = self._check_nan_inf(f_hat, f"decode_accum_{k}")
            f_hat = torch.clamp(f_hat, min=-10.0, max=10.0)
        
        return f_hat
    
    def forward(
        self, 
        drug_vector_BD, 
        target_BD=None, 
        coarse_prior_vector=None, 
        num_coarse_scales=2
    ):
        """(Documentation)"""
        if target_BD is None:
            target_BD = drug_vector_BD
        
        drug_vector_BD = self._check_nan_inf(drug_vector_BD, "forward_input")
        if coarse_prior_vector is not None:
            coarse_prior_vector = self._check_nan_inf(coarse_prior_vector, "coarse_prior")
        
        token_maps, quantized_features = self.encode(
            drug_vector_BD, coarse_prior_vector, num_coarse_scales
        )
        
        reconstructed = self.decode(token_maps)
        
        codebook_loss = 0.0
        commitment_loss = 0.0
        
        for k, (idx_k, h_k) in enumerate(zip(token_maps, quantized_features)):
            if coarse_prior_vector is not None and k < num_coarse_scales:
                source = coarse_prior_vector
                z_k = self.coarse_proj(source)
            else:
                z_k = self.scale_projs[k](drug_vector_BD)
            
            codebook_loss += F.mse_loss(h_k, z_k.detach(), reduction='mean')
            
            commitment_loss += F.mse_loss(z_k, h_k.detach(), reduction='mean')
        
        codebook_loss = codebook_loss / self.num_scales
        commitment_loss = commitment_loss / self.num_scales
        
        vq_loss = codebook_loss + self.beta * commitment_loss
        
        recon_loss = F.smooth_l1_loss(reconstructed, target_BD, reduction='mean', beta=1.0)
        
        recon_loss = self._check_nan_inf(recon_loss, "recon_loss")
        codebook_loss = self._check_nan_inf(codebook_loss, "codebook_loss")
        commitment_loss = self._check_nan_inf(commitment_loss, "commitment_loss")
        
        losses = {
            "recon": recon_loss,
            "codebook": codebook_loss,
            "commit": self.beta * commitment_loss,
            "total": recon_loss + codebook_loss + self.beta * commitment_loss,
        }
        
        return reconstructed, losses

class MedicalAwareSparseAttention(nn.Module):
    """(Documentation)"""
    def __init__(self, d_model: int, vocab_size: int, num_heads: int = 2, sparsity_ratio: float = 0.3):
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.num_heads = num_heads
        self.sparsity_ratio = sparsity_ratio
        
        self.multihead_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            batch_first=True
        )
        
        self.medical_relation = nn.Parameter(torch.eye(vocab_size) * 0.5 + torch.randn(vocab_size, vocab_size) * 0.1)
        
        self.sparsity_gate = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, 1),
            nn.Sigmoid()
        )
        
        self.output_proj = nn.Linear(d_model, d_model)
        self.layer_norm = nn.LayerNorm(d_model)
        
    def forward(self, query, key, value, token_ids):
        """(Documentation)"""
        B, L, d = key.shape
        
        attn_output, attn_weights = self.multihead_attn(query, key, value)  # [B, 1, d], [B, 1, L]
        attn_weights = attn_weights.squeeze(1)  # [B, L]
        
        if len(token_ids) > 0 and L > 0:
            if isinstance(token_ids, list):
                token_ids_tensor = torch.tensor(token_ids, device=key.device, dtype=torch.long)  # [L]
            else:
                token_ids_tensor = token_ids.to(key.device)  # [L]
            
            token_ids_tensor = torch.clamp(token_ids_tensor, 0, self.vocab_size - 1)
            
            relation_submatrix = self.medical_relation[token_ids_tensor][:, token_ids_tensor]  # [L, L]
            
            relation_submatrix = F.softmax(relation_submatrix, dim=-1)
            
            code_importance = relation_submatrix.sum(dim=0)  # [L]
            code_importance = F.softmax(code_importance, dim=0)
            
            attn_weights = attn_weights * code_importance.unsqueeze(0)  # [B, L]
            attn_weights = F.softmax(attn_weights, dim=-1)
        
        k = max(1, int(L * self.sparsity_ratio))
        topk_values, topk_indices = torch.topk(attn_weights, k, dim=-1)  # [B, k]
        
        sparse_attn_weights = torch.zeros_like(attn_weights)
        sparse_attn_weights.scatter_(1, topk_indices, topk_values)
        sparse_attn_weights = F.softmax(sparse_attn_weights, dim=-1)
        
        sparse_output = torch.bmm(sparse_attn_weights.unsqueeze(1), value)  # [B, 1, d]
        
        output = self.layer_norm(sparse_output + attn_output)
        output = self.output_proj(output)
        
        return output


class GatedResidualAttention(nn.Module):
    """(Documentation)"""
    def __init__(self, d_model: int, num_heads: int = 2, complexity_threshold: float = 0.5):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.complexity_threshold = complexity_threshold
        
        self.multihead_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            batch_first=True
        )
        
        self.complexity_estimator = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, 1),
            nn.Sigmoid()
        )
        
        self.gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 1),
            nn.Sigmoid()
        )
        
        self.output_proj = nn.Linear(d_model, d_model)
        self.layer_norm = nn.LayerNorm(d_model)
        
    def forward(self, query, key, value):
        """(Documentation)"""
        B, L, d = key.shape
        
        simple_agg = value.sum(dim=1, keepdim=True)  # [B, 1, d]
        
        attn_output, _ = self.multihead_attn(query, key, value)  # [B, 1, d]
        
        code_count_factor = torch.clamp(torch.tensor(L / 10.0, device=value.device), 0, 1)
        complexity_score = self.complexity_estimator(value.mean(dim=1))  # [B, 1]
        complexity_score = complexity_score.squeeze(-1) * code_count_factor  # [B]
        
        gate_input = torch.cat([simple_agg.squeeze(1), attn_output.squeeze(1)], dim=-1)  # [B, 2*d]
        gate_weight = self.gate(gate_input)  # [B, 1]
        
        adjusted_gate = gate_weight * complexity_score.unsqueeze(-1) + (1 - complexity_score.unsqueeze(-1)) * (1 - gate_weight)
        
        gated_output = adjusted_gate * attn_output + (1 - adjusted_gate) * simple_agg  # [B, 1, d]
        
        output = self.layer_norm(gated_output + query)
        output = self.output_proj(output)
        
        return output


# EHR ========================
class EHREncoder(nn.Module):
    def __init__(
        self,
        d_model: int = 64,
        vocab_size: int = 1000,
        patch_encoder: str = "sum",          # "sum" | "transformer" | "attn" | "medical_sparse" | "gated_residual"
        inter_model: str = "gru",            # "gru" | "transformer"
        use_cnn: bool = False,
        cnn_kernel_size: int = 3,
        config: dict = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.dropout = nn.Dropout(0.5)
        self.value_emb = nn.Embedding(vocab_size, d_model)
        self.max_tokens = 64
        self.max_patches = 64
        self.patch_encoder = patch_encoder
        self.inter_model = inter_model
        self.use_cnn = use_cnn
        self.config = config if config is not None else {}

        if self.patch_encoder == "attn":
            self.pma_query = nn.Parameter(torch.randn(1, 1, d_model))
            self.pma_attn = nn.MultiheadAttention(d_model, num_heads=2, batch_first=True)
        
        elif self.patch_encoder == "medical_sparse":
            params = self.config.get('patch_encoder_params', {}).get('medical_sparse', {})
            num_heads = params.get('num_heads', 2)
            sparsity_ratio = params.get('sparsity_ratio', 0.3)
            self.medical_sparse_attn = MedicalAwareSparseAttention(
                d_model=d_model,
                vocab_size=vocab_size,
                num_heads=num_heads,
                sparsity_ratio=sparsity_ratio
            )
            self.medical_query = nn.Parameter(torch.randn(1, 1, d_model))
        
        elif self.patch_encoder == "gated_residual":
            params = self.config.get('patch_encoder_params', {}).get('gated_residual', {})
            num_heads = params.get('num_heads', 2)
            complexity_threshold = params.get('complexity_threshold', 0.5)
            self.gated_residual_attn = GatedResidualAttention(
                d_model=d_model,
                num_heads=num_heads,
                complexity_threshold=complexity_threshold
            )
            self.gated_query = nn.Parameter(torch.randn(1, 1, d_model))

        elif self.patch_encoder == "transformer":
            self.token_pos_emb = nn.Embedding(self.max_tokens, d_model)
            enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=2, dim_feedforward=d_model, batch_first=True)
            self.intra_encoder = nn.TransformerEncoder(enc_layer, num_layers=1)
            
        elif self.patch_encoder == "fastformer":
            self.intra_fastformer = Fastformer(dim=d_model, decode_dim=d_model)

        self.gru = nn.GRU(input_size=d_model, hidden_size=d_model, batch_first=True)

        self.patch_pos_emb = nn.Embedding(self.max_patches, d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=2, dim_feedforward=d_model, batch_first=True)
        self.inter_encoder = nn.TransformerEncoder(enc_layer, num_layers=1)
        
        if self.inter_model == "fastformer":
            self.inter_fastformer = Fastformer(dim=d_model, decode_dim=d_model)



    
    def _encode_single_patch(self, token_ids, device):
        ids = torch.as_tensor(token_ids, dtype=torch.long, device=device).unsqueeze(0)  # [1,L]
        patch_emb = self.dropout(self.value_emb(ids))                                          # [1,L,d]

        if self.patch_encoder == "sum":
            return patch_emb.sum(dim=1).squeeze(0)

        if self.patch_encoder == "transformer":
            pos = torch.arange(ids.size(1), device=device).unsqueeze(0)
            patch_emb = patch_emb + self.token_pos_emb(pos.clamp(max=self.max_tokens - 1))
            h = self.intra_encoder(patch_emb)
            return h.sum(dim=1).squeeze(0)
        
        if self.patch_encoder == "attn":
            q = self.pma_query.expand(1, -1, -1)              
            attn_patch_emb, _ = self.pma_attn(q, patch_emb, patch_emb)

            sum_patch_emb = patch_emb.sum(dim=1).squeeze(0)
            patch_emb = attn_patch_emb + sum_patch_emb
            return patch_emb.squeeze(0).squeeze(0)
        
        if self.patch_encoder == "medical_sparse":
            q = self.medical_query.expand(1, -1, -1)  # [1, 1, d]
            output = self.medical_sparse_attn(q, patch_emb, patch_emb, token_ids)
            return output.squeeze(0).squeeze(0)  # [d]
        
        if self.patch_encoder == "gated_residual":
            q = self.gated_query.expand(1, -1, -1)  # [1, 1, d]
            output = self.gated_residual_attn(q, patch_emb, patch_emb)
            return output.squeeze(0).squeeze(0)  # [d]
            
        if self.patch_encoder == "fastformer":
            mask = torch.ones(1, self.d_model, device=device, dtype=torch.bool)
            h = self.intra_fastformer(patch_emb, mask)
            return h.sum(dim=1).squeeze(0)
        
    def forward(self, patches):
        device = next(self.parameters()).device

        patch_embs = []
        for p in patches:
            patch_embs.append(self._encode_single_patch(p, device))
        patch_embs = torch.stack(patch_embs, dim=0).unsqueeze(0)  # [1, P, d]
        
        if self.inter_model == "gru":
            patch_embs, _ = self.gru(patch_embs)   # [1,P,d]
            return patch_embs

        elif self.inter_model == "transformer":
            pos = torch.arange(patch_embs.size(1), device=device).unsqueeze(0)
            trans_patch_embs = patch_embs + self.patch_pos_emb(pos.clamp(max=self.max_patches - 1))
            trans_patch_embs = self.inter_encoder(trans_patch_embs)

            gru_patch_embs, _ = self.gru(patch_embs)
            patch_embs = gru_patch_embs + trans_patch_embs
            return patch_embs
            
        elif self.inter_model == "fastformer":
            mask = torch.ones(1, self.d_model, device=device, dtype=torch.bool)
            fastformer_patch_embs = self.inter_fastformer(patch_embs, mask)
            
            gru_patch_embs, _ = self.gru(patch_embs)
            patch_embs = gru_patch_embs + fastformer_patch_embs
            return patch_embs

# Graph===============
class TransformerEncoder(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers):
        super(TransformerEncoder, self).__init__()
        self.encoder = nn.TransformerEncoderLayer(d_model=input_size, nhead=2, dim_feedforward=hidden_size) 
        self.transformer = nn.TransformerEncoder(self.encoder, num_layers=num_layers)


    def forward(self, x, src_mask):
        """(Documentation)"""
        x = x.transpose(0, 1) # seq_len, batch, dim
        x = self.transformer(x, src_key_padding_mask=src_mask)
        # print(src_mask.sum(dim=1)) 

        x = x.transpose(0, 1) # b,seq, dim
        mask = ~src_mask
        avg = torch.sum(mask, dim=1).unsqueeze(dim=1) # smile_num, 1
        x = torch.bmm(mask.unsqueeze(1).float(), x).squeeze() # Smile_num, dim; 
        x = x / avg
        return x

class SubGraphNetwork(nn.Module):
    def __init__(self, sub_embed, emb_dim, smile_num, drug_vq=False, VQ_para=None, config=None):
        
        super(SubGraphNetwork, self).__init__()
        self.config = config if config is not None else {}
        self.sub_emb = sub_embed # sub_num = [unknown + voc]

        self.transformer = TransformerEncoder(emb_dim, emb_dim, 2) 
        self.smile_emb_id = nn.Embedding(smile_num, emb_dim)
        self.recency_emb = nn.Embedding(30, emb_dim) 
        self.degree_emb = nn.Embedding(30, emb_dim)
        self.dropout = nn.Dropout(p=0.5, inplace=False)

        self.init_weights()

        self.ff = nn.Linear(emb_dim, emb_dim, bias=False)

        self.drug_vq = drug_vq
        if self.drug_vq:
            print('Drug VQ (1D Vector Quantization)================================')
            self.vq_para = VQ_para
            print(self.vq_para)
            self.Vq = self.vq_para[2]
            
            use_1d_vq = self.config.get('USE_1D_VQ', True)
            
            if use_1d_vq:
                print('  [+] 使用一维向量量化 (DrugMSQ1D)')
                self.mlp_vector = nn.Sequential(
                    nn.Linear(emb_dim * 2, emb_dim),
                    nn.LayerNorm(emb_dim),
                    nn.ReLU(),
                    nn.Dropout(0.1)
                )
                
                num_scales = self.config.get('VQ_1D_num_scales', 4)
                dropout_vq = self.config.get('VQ_1D_dropout', 0.1)
                use_layer_norm = self.config.get('VQ_1D_use_layer_norm', True)
                residual_scale = self.config.get('VQ_1D_residual_scale', 0.5)
                
                self.msq = DrugMSQ1D(
                    emb_dim=emb_dim,
                    Cq=self.vq_para[1],
                    Vq=self.vq_para[2],
                    using_znorm=self.vq_para[3],
                    beta=self.vq_para[4],
                    num_scales=num_scales,
                    dropout=dropout_vq,
                    use_layer_norm=use_layer_norm,
                    residual_scale=residual_scale
                )
            else:
                print('  [+] 使用二维矩阵量化 (DrugMSQ)')
                self.mlp_matrix = nn.Sequential(
                    nn.Linear(emb_dim * 2, self.Vq * self.Vq),
                    nn.ReLU(),
                )
                self.mlp_vector = nn.Sequential(
                    nn.Linear(self.Vq * self.Vq, emb_dim),
                    nn.ReLU(),
                )
                phi_kernel_size = self.config.get('VQ_phi_kernel_size', 3) if hasattr(self, 'config') and self.config else 3
                self.msq = DrugMSQ(
                    patch_nums=self.vq_para[0],
                    Cq=self.vq_para[1],
                    Vq=self.vq_para[2],
                    using_znorm=self.vq_para[3],
                    beta=self.vq_para[4],
                    phi_kernel_size=phi_kernel_size
                )
            
            self.use_1d_vq = use_1d_vq
        else:
            print('Drug ori process===========================================')
            self.use_1d_vq = False
        
        self.precomputed_recency_padded = None
        self.precomputed_degree_padded = None
        self.is_precomputed = False
        

    def init_weights(self):
        """Initialize weights."""
        initrange = 0.1
        nn.init.xavier_uniform_(self.smile_emb_id.weight)
        nn.init.xavier_uniform_(self.recency_emb.weight)
        nn.init.xavier_uniform_(self.degree_emb.weight)

    def precompute_structure_features(self, smile_sub_matrix, smile_sub_recency, smile_sub_degree):
        """(Documentation)"""
        print("正在预计算药物结构特征...")
        with torch.no_grad():
            _, lens = get_indices(smile_sub_matrix)
            lens_list = lens.tolist() if isinstance(lens, torch.Tensor) else lens
            
            recency_values = get_nonzero_values(smile_sub_recency)
            recency_splits = torch.split(recency_values, lens_list)
            recency_sorted = [torch.argsort(v) for v in recency_splits]
            self.precomputed_recency_padded = pad_sequence(
                recency_sorted, batch_first=True, padding_value=0
            ).long()
            
            degree_values = get_nonzero_values(smile_sub_degree)
            degree_splits = torch.split(degree_values, lens_list)
            degree_sorted = [torch.argsort(v) for v in degree_splits]
            self.precomputed_degree_padded = pad_sequence(
                degree_sorted, batch_first=True, padding_value=0
            ).long()
            
            self.is_precomputed = True
        
        print(f"预计算完成！")

    # import torchsnooper
    # @torchsnooper.snoop()
    def get_embedding(self, smile_sub_matrix, smile_sub_recency, smile_sub_degree):
        # smile-sub indice
        sub_ids, lens = get_indices(smile_sub_matrix)
        smile_sub_seq = [v for v in torch.split(sub_ids, lens)]
        padded_sequences = pad_sequence(smile_sub_seq, batch_first=True, padding_value=0).long()
        sub_embs = self.sub_emb(padded_sequences)
        mask = (padded_sequences == 0).bool()

        if self.is_precomputed:
            recency_embs = self.recency_emb(self.precomputed_recency_padded)
        else:
            smile_sub_recency = get_nonzero_values(smile_sub_recency)
            recency_splits = torch.split(smile_sub_recency, lens.tolist() if isinstance(lens, torch.Tensor) else lens)
            smile_sub_recency = [torch.argsort(v) for v in recency_splits]
            padded_sequences = pad_sequence(smile_sub_recency, batch_first=True, padding_value=0).long()
            recency_embs = self.recency_emb(padded_sequences)

        if self.is_precomputed:
            degree_embs = self.degree_emb(self.precomputed_degree_padded)
        else:
            smile_sub_degree = get_nonzero_values(smile_sub_degree)
            degree_splits = torch.split(smile_sub_degree, lens.tolist() if isinstance(lens, torch.Tensor) else lens)
            smile_sub_degree = [torch.argsort(v) for v in degree_splits]
            padded_sequences = pad_sequence(smile_sub_degree, batch_first=True, padding_value=0).long()
            degree_embs = self.degree_emb(padded_sequences)

        # intergrate
        emb = self.dropout(self.ff(recency_embs + degree_embs)) + sub_embs

        return emb, mask


    def graph_transformer(self, input, src_mask):
        """
        input: [sub,sub,sub], [pos, pos, pos];
        :return:
        """
        smile_rep = self.transformer(input, src_mask)
        return smile_rep


    def sum(self, smile_embs, split_point):
        """
        split_point: list[3,4,2]
        """
        sum_vectors = [torch.sum(v, 0) for v in torch.split(smile_embs, split_point)] 
        return torch.stack(sum_vectors) # molecular , B

    # import torchsnooper
    # @torchsnooper.snoop()
    def forward(self, inputs, query=None, graph_memory=None):
        """(Documentation)"""
        smile_sub_matrix, recency_matrix, degree_matrix, drug_smile_matrix = inputs

        emb, mask = self.get_embedding(smile_sub_matrix, recency_matrix, degree_matrix)

        smile_rep = self.graph_transformer(emb, mask)
        smile_rep = smile_rep + self.smile_emb_id.weight

        if self.drug_vq:
            D = drug_smile_matrix.size(0)
            E = query.size(1)                         # emb_dim (=64)

            logits = torch.matmul(query, smile_rep.t()) # (131,259)
            mask_invalid = (drug_smile_matrix <= 0) # 131,259
            logits_masked = logits.masked_fill(mask_invalid, float('-inf')) #  131,259

            attn = F.softmax(logits_masked, dim=-1)               # (D, S)

            drug_smiles_rep = attn @ smile_rep.contiguous()     # (D, S) @ (S, E) -> (D, E)

            fused = torch.cat([query, drug_smiles_rep], dim=-1)  # (D, 2*E)
            
            if self.use_1d_vq:
                drug_vector = self.mlp_vector(fused)  # (D, E)
                
                num_coarse_scales = self.config.get('VQ_num_coarse_scales', 2)
                drug_vector, vq_loss = self.msq(
                    drug_vector, 
                    drug_vector,
                    coarse_prior_vector=graph_memory,
                    num_coarse_scales=num_coarse_scales
                )
                
                return drug_vector, vq_loss
            else:
                drug_matrix = self.mlp_matrix(fused)                  # (D, g*g)
                drug_matrix = drug_matrix.view(D, self.Vq, self.Vq)               # (D, g, g)
                drug_matrix = torch.tanh(drug_matrix)
                drug_matrix = F.layer_norm(drug_matrix, (self.Vq, self.Vq))

                drug_matrix, vq_loss = self.msq(drug_matrix, drug_matrix)

                flat = drug_matrix.view(D, -1)
                drug_rep = self.mlp_vector(flat)                      # (D, E)

                return drug_rep, vq_loss
        else:
            drug_attn = F.softmax(torch.matmul(query, smile_rep.t()), dim=-1) #(131,259)
            drug_rep = drug_attn.matmul(smile_rep) # 131,64
            drug_rep = F.normalize(drug_rep, p=2, dim=1)

            return drug_rep, 0.0

class SubAttention(nn.Module):
    """whole/before history->repeat/explore module"""
    def __init__(self, query_size, key_size, hidden_size):
        super(SubAttention, self).__init__()
        self.linear_key = nn.Linear(key_size, hidden_size, bias=False)
        self.linear_query = nn.Linear(query_size, hidden_size, bias=True)
        self.v = nn.Linear(hidden_size, 1, bias=False)
        self.hidden_size = hidden_size

    def matching(self, query, key, mask=None):
        '''
        :param query: [batch_size, query_seq_len, query_size]
        :param key: [batch_size, key_seq_len, key_size]
        :param mask: [batch_size, query_seq_len, key_seq_len]
        :return: [batch_size, query_seq_len, key_seq_len]
        '''
        wq = self.linear_query(query)
        wq = wq.unsqueeze(-2)
        uh = self.linear_key(key)
        uh = uh.unsqueeze(-3) 
        wuc = wq + uh
        wquh = torch.tanh(wuc)
        attn = self.v(wquh).squeeze(-1)
        if mask is not None:
            attn = attn.masked_fill(~mask, -float('inf'))
        return attn # B, 1, sub

    def score(self, query, key, softmax_dim=-1, mask=None):
        attn = self.matching(query, key, mask) # B,1,sub
        norm_attn = F.softmax(attn, dim=softmax_dim)
        if mask is not None:
            norm_attn = norm_attn.masked_fill(~mask, 0)
        return attn, norm_attn

    def forward(self, query, key, value, mask=None):
        '''
        :param query: [batch_size, query_seq_len, query_size]
        :param key: [batch_size, key_seq_len, key_size]
        :param value: [batch_size, value_seq_len=key_seq_len, value_size]
        :param mask: [batch_size, query_seq_len, key_seq_len]
        :return: [batch_size, query_seq_len, value_size]
        '''
        attn, norm_attn = self.score(query, key, mask=mask) # attn score
        h = torch.bmm(norm_attn.view(-1, norm_attn.size(-2), norm_attn.size(-1)), value.view(-1, value.size(-2), value.size(-1)))

        return h.view(list(value.size())[:-2]+[norm_attn.size(-2), -1]), attn, norm_attn

class DiagnosisMSQ1D(nn.Module):
    """(Documentation)"""
    def __init__(
        self, 
        emb_dim, 
        Cq, 
        Vq, 
        using_znorm=True, 
        beta=0.25, 
        num_scales=4,
        dropout=0.1,
        use_layer_norm=True,
        residual_scale=0.5,
        **kwargs
    ):
        super().__init__()
        self.emb_dim = emb_dim
        self.Cq = Cq
        self.Vq = Vq
        self.using_znorm = using_znorm
        self.base_beta = beta
        self.beta = beta
        self.num_scales = num_scales
        self.dropout_p = dropout
        self.use_layer_norm = use_layer_norm
        self.base_residual_scale = residual_scale
        self.residual_scale = residual_scale
        
        self.use_dynamic_beta = kwargs.get('use_dynamic_beta', False)
        self.beta_warmup_epochs = kwargs.get('beta_warmup_epochs', 10)
        self.beta_min = kwargs.get('beta_min', 0.1)
        self.beta_max = kwargs.get('beta_max', 1.0)
        self.beta_usage_factor = kwargs.get('beta_usage_factor', 0.5)
        self.current_epoch = 0
        self.last_usage_ratio = 0.0
        
        self.use_ema_codebook = kwargs.get('use_ema_codebook', False)
        self.ema_decay = kwargs.get('ema_decay', 0.99)
        self.use_frequency_weighted_ema = kwargs.get('use_frequency_weighted_ema', False)
        
        self.use_dead_codebook_revival = kwargs.get('use_dead_codebook_revival', False)
        self.dead_codebook_threshold = kwargs.get('dead_codebook_threshold', 300)
        
        self.use_learnable_residual = kwargs.get('use_learnable_residual', False)
        self.use_gated_residual = kwargs.get('use_gated_residual', False)
        if self.use_learnable_residual:
            self.learnable_residual_scales = nn.ParameterList([
                nn.Parameter(torch.ones(1)) for _ in range(num_scales)
            ])
        if self.use_gated_residual:
            self.residual_gates = nn.ParameterList([
                nn.Parameter(torch.ones(1)) for _ in range(num_scales)
            ])
        
        scale_codebook_sizes = kwargs.get('scale_codebook_sizes', [])
        self.use_adaptive_scales = len(scale_codebook_sizes) > 0
        if self.use_adaptive_scales:
            self.scale_codebooks = nn.ModuleList([
                nn.Embedding(scale_codebook_sizes[k] if k < len(scale_codebook_sizes) else Vq, Cq)
                for k in range(num_scales)
            ])
            for cb in self.scale_codebooks:
                nn.init.xavier_uniform_(cb.weight)
        else:
            self.scale_codebooks = None
        
        self.scale_projs = nn.ModuleList([
            nn.Sequential(
                nn.Linear(emb_dim, Cq, bias=False),
                nn.LayerNorm(Cq) if use_layer_norm else nn.Identity(),
                nn.Dropout(dropout) if dropout > 0 else nn.Identity()
            )
            for _ in range(num_scales)
        ])
        
        self.codebook = nn.Embedding(Vq, Cq)
        nn.init.xavier_uniform_(self.codebook.weight)
        
        if self.use_ema_codebook:
            self.register_buffer('codebook_ema', self.codebook.weight.clone())
            self.register_buffer('codebook_usage_count', torch.zeros(Vq))
            if self.use_frequency_weighted_ema:
                self.register_buffer('codebook_ema_weight', self.codebook.weight.clone())
            else:
                self.codebook_ema_weight = None
        else:
            self.codebook_ema = None
            self.codebook_usage_count = None
            self.codebook_ema_weight = None
        
        if self.use_dead_codebook_revival:
            self.register_buffer('unactivated_count', -torch.ones(Vq))
        else:
            self.unactivated_count = None
        
        self.phi = nn.ModuleList([
            nn.Sequential(
                nn.Linear(Cq, emb_dim, bias=True),
                nn.LayerNorm(emb_dim) if use_layer_norm else nn.Identity(),
                nn.Dropout(dropout) if dropout > 0 else nn.Identity()
            )
            for _ in range(num_scales)
        ])
        
        self._init_weights()
    
    def _init_weights(self):
        for module in self.scale_projs:
            for m in module:
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight, gain=0.5)
        for module in self.phi:
            for m in module:
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight, gain=0.5)
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0.0)
    
    def _check_nan_inf(self, tensor, name="tensor"):
        if torch.isnan(tensor).any():
            tensor = torch.where(torch.isnan(tensor), torch.zeros_like(tensor), tensor)
        if torch.isinf(tensor).any():
            tensor = torch.clamp(tensor, min=-10.0, max=10.0)
        return tensor
    
    def _quantize_vector(self, z_BCq, scale_idx=None):
        """(Documentation)"""
        z_BCq = self._check_nan_inf(z_BCq, "quantize_input")
        z_BCq = torch.clamp(z_BCq, min=-10.0, max=10.0)
        
        if self.use_adaptive_scales and scale_idx is not None and self.scale_codebooks is not None:
            codebook_to_use = self.scale_codebooks[scale_idx].weight
            codebook_size = self.scale_codebooks[scale_idx].num_embeddings
        else:
            codebook_to_use = self.codebook.weight
            codebook_size = self.Vq
        
        if self.use_ema_codebook and hasattr(self, 'codebook_ema'):
            if not self.training:
                if self.use_adaptive_scales and scale_idx is not None:
                    codebook_to_use = self.codebook_ema[:codebook_size]
                else:
                    codebook_to_use = self.codebook_ema
        
        if self.using_znorm:
            zN = F.normalize(z_BCq, dim=-1, eps=1e-8)
            cb = F.normalize(codebook_to_use, dim=1, eps=1e-8)
            similarity = zN @ cb.t()
            similarity = torch.clamp(similarity, min=-1.0, max=1.0)
            idx = torch.argmax(similarity, dim=1)
        else:
            dist = torch.cdist(z_BCq, codebook_to_use, p=2)
            dist = self._check_nan_inf(dist, "distance")
            idx = torch.argmin(dist, dim=1)
        
        h_quantized = codebook_to_use[idx]
        h_quantized = h_quantized + (z_BCq - h_quantized).detach()
        
        return idx, h_quantized
    
    def encode(self, diag_vector_BD):
        B, D = diag_vector_BD.shape
        assert D == self.emb_dim, f"Expected emb_dim={self.emb_dim}, got {D}"
        
        f = diag_vector_BD.clone()
        f = self._check_nan_inf(f, "encode_input")
        
        token_maps = []
        quantized_features = []
        
        for k in range(self.num_scales):
            z_k = self.scale_projs[k](f)
            idx_k, h_k = self._quantize_vector(z_k, scale_idx=k)
            token_maps.append(idx_k)
            quantized_features.append(h_k)
            
            f_recon = self.phi[k](h_k)
            f_recon = torch.clamp(f_recon, min=-5.0, max=5.0)
            f_recon = self.residual_scale * f_recon
            f = f - f_recon
            f = self._check_nan_inf(f, f"residual_scale_{k}")
            f = torch.clamp(f, min=-10.0, max=10.0)
        
        return token_maps, quantized_features
    
    def decode(self, token_maps):
        B = token_maps[0].size(0)
        f_hat = None
        
        for k, idx_k in enumerate(token_maps):
            h_k = self.codebook(idx_k)
            scale_recon = self.phi[k](h_k)
            scale_recon = self._check_nan_inf(scale_recon, f"decode_scale_{k}")
            scale_recon = torch.clamp(scale_recon, min=-5.0, max=5.0)
            scale_recon = self.residual_scale * scale_recon
            
            if f_hat is None:
                f_hat = scale_recon
            else:
                f_hat = f_hat + scale_recon
            f_hat = self._check_nan_inf(f_hat, f"decode_accum_{k}")
            f_hat = torch.clamp(f_hat, min=-10.0, max=10.0)
        
        return f_hat
    
    def update_beta(self, epoch=None, usage_ratio=None):
        """(Documentation)"""
        if not self.use_dynamic_beta:
            return
        
        if epoch is not None:
            self.current_epoch = epoch
        
        if usage_ratio is not None:
            self.last_usage_ratio = usage_ratio
        
        if self.current_epoch < self.beta_warmup_epochs:
            warmup_progress = self.current_epoch / max(self.beta_warmup_epochs, 1)
            warmup_beta = self.beta_min + (self.base_beta - self.beta_min) * warmup_progress
        else:
            warmup_beta = self.base_beta
        
        usage_adjusted_beta = warmup_beta * (1.0 + self.beta_usage_factor * (1.0 - self.last_usage_ratio))
        
        self.beta = max(self.beta_min, min(self.beta_max, usage_adjusted_beta))
    
    def forward(self, diag_vector_BD, target_BD=None):
        if target_BD is None:
            target_BD = diag_vector_BD
        
        diag_vector_BD = self._check_nan_inf(diag_vector_BD, "forward_input")
        token_maps, quantized_features = self.encode(diag_vector_BD)
        reconstructed = self.decode(token_maps)
        
        codebook_loss = 0.0
        commitment_loss = 0.0
        
        for k, (idx_k, h_k) in enumerate(zip(token_maps, quantized_features)):
            z_k = self.scale_projs[k](diag_vector_BD)
            codebook_loss += F.mse_loss(h_k, z_k.detach(), reduction='mean')
            commitment_loss += F.mse_loss(z_k, h_k.detach(), reduction='mean')
        
        codebook_loss = codebook_loss / self.num_scales
        commitment_loss = commitment_loss / self.num_scales
        
        all_tokens = []
        for idx_k in token_maps:
            all_tokens.extend(idx_k.cpu().numpy().tolist())
        unique_tokens = len(set(all_tokens))
        total_possible = self.Vq * self.num_scales
        usage_ratio = unique_tokens / total_possible if total_possible > 0 else 0.0
        
        if self.use_ema_codebook and self.training:
            with torch.no_grad():
                if self.use_frequency_weighted_ema:
                    epsilon = 1e-5
                    M = self.Vq
                    B = diag_vector_BD.size(0)
                    
                    for k, idx_k in enumerate(token_maps):
                        z_k = self.scale_projs[k](diag_vector_BD)
                        encodings = F.one_hot(idx_k, M).float()  # (B, M)
                        
                        self.codebook_usage_count = (
                            self.ema_decay * self.codebook_usage_count + 
                            (1 - self.ema_decay) * encodings.sum(dim=0)
                        )
                        
                        n = self.codebook_usage_count.sum()
                        if n > 0:
                            self.codebook_usage_count = (
                                (self.codebook_usage_count + epsilon) / 
                                (n + M * epsilon) * n
                            )
                        
                        dw = torch.matmul(encodings.t(), z_k)  # (M, Cq)
                        
                        self.codebook_ema_weight = (
                            self.ema_decay * self.codebook_ema_weight + 
                            (1 - self.ema_decay) * dw
                        )
                        
                        self.codebook_ema = (
                            self.codebook_ema_weight / 
                            (self.codebook_usage_count.unsqueeze(-1) + epsilon)
                        )
                    
                    self.codebook.weight.data.copy_(self.codebook_ema.data)
                else:
                    for idx_k in token_maps:
                        self.codebook_usage_count.scatter_add_(0, idx_k, torch.ones_like(idx_k, dtype=torch.float32))
                    
                    for k, (idx_k, h_k) in enumerate(zip(token_maps, quantized_features)):
                        z_k = self.scale_projs[k](diag_vector_BD)
                        for vq_idx in range(self.Vq):
                            mask = (idx_k == vq_idx)
                            if mask.any():
                                used_z = z_k[mask].mean(dim=0)
                                self.codebook_ema[vq_idx] = (
                                    self.ema_decay * self.codebook_ema[vq_idx] + 
                                    (1 - self.ema_decay) * used_z
                                )
                    
                    self.codebook.weight.data.copy_(self.codebook_ema.data)
        
        if self.use_dynamic_beta:
            self.update_beta(usage_ratio=usage_ratio)
        
        vq_loss = codebook_loss + self.beta * commitment_loss
        
        recon_loss = F.smooth_l1_loss(reconstructed, target_BD, reduction='mean', beta=1.0)
        
        cos_sim = F.cosine_similarity(reconstructed, target_BD, dim=-1).mean()
        
        quant_error = torch.norm(reconstructed - target_BD, p='fro') / (target_BD.numel() ** 0.5)
        
        recon_loss = self._check_nan_inf(recon_loss, "recon_loss")
        codebook_loss = self._check_nan_inf(codebook_loss, "codebook_loss")
        commitment_loss = self._check_nan_inf(commitment_loss, "commitment_loss")
        
        codebook_usage = torch.zeros(self.Vq, device=diag_vector_BD.device)
        for idx_k in token_maps:
            codebook_usage.scatter_add_(0, idx_k, torch.ones_like(idx_k, dtype=torch.float32))
        dead_codebook_count = (codebook_usage == 0).sum().item()
        dead_codebook_ratio = dead_codebook_count / self.Vq if self.Vq > 0 else 0.0
        
        revival_count = 0
        if self.use_dead_codebook_revival and self.training:
            with torch.no_grad():
                self.unactivated_count += 1
                
                for idx_k in token_maps:
                    for idx in idx_k:
                        idx_item = idx.item()
                        if idx_item < self.Vq:
                            self.unactivated_count[idx_item] = 0
                
                unactivated_mask = self.unactivated_count > self.dead_codebook_threshold
                
                if unactivated_mask.any():
                    activated_mask = (self.unactivated_count >= 0) & (self.unactivated_count < 100)
                    activated_indices = torch.where(activated_mask)[0]
                    
                    if len(activated_indices) > 0:
                        unactivated_indices = torch.where(unactivated_mask)[0]
                        import random
                        
                        import random
                        for unactivated_idx in unactivated_indices:
                            random_activated_idx = activated_indices[random.randint(0, len(activated_indices) - 1)]
                            
                            base_code = self.codebook.weight[random_activated_idx].clone()
                            noise = torch.randn_like(base_code) * (1.0 / 1024.0)
                            new_code = base_code + noise
                            
                            self.codebook.weight[unactivated_idx] = new_code
                            
                            if self.use_ema_codebook:
                                self.codebook_ema[unactivated_idx] = new_code
                                if self.codebook_ema_weight is not None:
                                    self.codebook_ema_weight[unactivated_idx] = new_code * (
                                        self.codebook_usage_count[unactivated_idx] + 1e-5
                                    )
                            
                            self.unactivated_count[unactivated_idx] = 0
                        
                        revival_count = len(unactivated_indices)
        
        losses = {
            "recon": recon_loss,
            "codebook": codebook_loss,
            "commit": self.beta * commitment_loss,
            "total": recon_loss + codebook_loss + self.beta * commitment_loss,
            "usage_ratio": usage_ratio,
            "beta": self.beta,
            "dead_codebook_count": dead_codebook_count,
            "dead_codebook_ratio": dead_codebook_ratio,
            "codebook_usage": codebook_usage,
            "cos_sim": cos_sim,
            "quant_error": quant_error,
            "revival_count": revival_count,
        }
        
        return reconstructed, losses

class ConditionalDiagnosisMSQ(nn.Module):
    """(Documentation)"""
    def __init__(
        self, 
        emb_dim, 
        Cq, 
        Vq_common, 
        Vq_rare, 
        num_scales=4,
        rare_loss_weight=2.0,
        using_znorm=True,
        beta=0.25,
        dropout=0.1,
        use_layer_norm=True,
        residual_scale=0.5,
        use_dynamic_beta=False,
        beta_warmup_epochs=10,
        beta_min=0.1,
        beta_max=1.0,
        beta_usage_factor=0.5,
        use_ema_codebook=False,
        ema_decay=0.99,
        use_frequency_weighted_ema=False,
        use_dead_codebook_revival=False,
        dead_codebook_threshold=300,
        use_learnable_residual=False,
        use_gated_residual=False
    ):
        super().__init__()
        self.emb_dim = emb_dim
        self.rare_loss_weight = rare_loss_weight
        
        self.common_msq = DiagnosisMSQ1D(
            emb_dim, Cq, Vq_common, using_znorm, beta, 
            num_scales, dropout, use_layer_norm, residual_scale,
            use_dynamic_beta=use_dynamic_beta,
            beta_warmup_epochs=beta_warmup_epochs,
            beta_min=beta_min,
            beta_max=beta_max,
            beta_usage_factor=beta_usage_factor,
            use_ema_codebook=use_ema_codebook,
            ema_decay=ema_decay,
            use_frequency_weighted_ema=use_frequency_weighted_ema,
            use_dead_codebook_revival=use_dead_codebook_revival,
            dead_codebook_threshold=dead_codebook_threshold,
            use_learnable_residual=use_learnable_residual,
            use_gated_residual=use_gated_residual
        )
        
        self.rare_msq = DiagnosisMSQ1D(
            emb_dim, Cq, Vq_rare, using_znorm, beta,
            num_scales, dropout, use_layer_norm, residual_scale,
            use_dynamic_beta=use_dynamic_beta,
            beta_warmup_epochs=beta_warmup_epochs,
            beta_min=beta_min,
            beta_max=beta_max,
            beta_usage_factor=beta_usage_factor,
            use_ema_codebook=use_ema_codebook,
            ema_decay=ema_decay,
            use_frequency_weighted_ema=use_frequency_weighted_ema,
            use_dead_codebook_revival=use_dead_codebook_revival,
            dead_codebook_threshold=dead_codebook_threshold,
            use_learnable_residual=use_learnable_residual,
            use_gated_residual=use_gated_residual
        )
    
    def update_beta(self, epoch=None, usage_ratio=None):
        """(Documentation)"""
        if hasattr(self, 'common_msq'):
            self.common_msq.update_beta(epoch=epoch, usage_ratio=usage_ratio)
        if hasattr(self, 'rare_msq'):
            self.rare_msq.update_beta(epoch=epoch, usage_ratio=usage_ratio)
    
    def forward(self, diag_emb, is_rare_mask):
        """(Documentation)"""
        common_mask = ~is_rare_mask
        rare_mask = is_rare_mask
        
        result = torch.zeros_like(diag_emb)
        vq_loss_total = 0.0
        
        if common_mask.any():
            common_emb = diag_emb[common_mask]
            common_vq, common_losses = self.common_msq(common_emb)
            result[common_mask] = common_vq
            vq_loss_total += common_losses.get("total", torch.tensor(0.0, device=diag_emb.device))
        
        if rare_mask.any():
            rare_emb = diag_emb[rare_mask]
            rare_vq, rare_losses = self.rare_msq(rare_emb)
            result[rare_mask] = rare_vq
            rare_loss = rare_losses.get("total", torch.tensor(0.0, device=diag_emb.device))
            vq_loss_total += rare_loss * self.rare_loss_weight
        
        return result, vq_loss_total

class GraphEnhancedDiagnosisEmbedding(nn.Module):
    """(Documentation)"""
    def __init__(self, diag_adj, emb_dim, num_layers=2):
        super().__init__()
        self.emb_dim = emb_dim
        self.num_layers = num_layers
        
        if diag_adj is not None:
            if isinstance(diag_adj, torch.Tensor):
                adj_np = diag_adj.cpu().numpy() if diag_adj.is_cuda else diag_adj.numpy()
            else:
                adj_np = np.array(diag_adj)
            
            adj_np = adj_np + np.eye(adj_np.shape[0])
            rowsum = adj_np.sum(axis=1)
            d_inv_sqrt = np.power(rowsum, -0.5).flatten()
            d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.0
            d_mat_inv_sqrt = np.diag(d_inv_sqrt)
            adj_normalized = d_mat_inv_sqrt @ adj_np @ d_mat_inv_sqrt
            
            self.adj = torch.FloatTensor(adj_normalized)
            self.use_graph = True
        else:
            self.adj = None
            self.use_graph = False
        
        if self.use_graph:
            self.gcn_layers = nn.ModuleList([
                nn.Linear(emb_dim, emb_dim) for _ in range(num_layers)
            ])
    
    def forward(self, diag_emb_id, device=None):
        """(Documentation)"""
        if not self.use_graph or self.adj is None:
            return diag_emb_id
        
        if device is not None:
            adj = self.adj.to(device)
        else:
            adj = self.adj.to(diag_emb_id.device)
        
        h = diag_emb_id
        for gcn_layer in self.gcn_layers:
            h = torch.mm(adj, h)
            h = gcn_layer(h)
            h = F.relu(h)
        
        diag_emb_enhanced = diag_emb_id + h
        return diag_emb_enhanced
