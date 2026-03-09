#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2023/6/5 14:05
# @Author  : Anonymous
# @Site    : 
# @File    : models.py
# @Software: PyCharm

# #Desc: dropout 0.6  
import torch
import math
import itertools
import time
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from utils import build_map
from model.modules import Fastformer, EHREncoder, DiagnosisMSQ1D, ConditionalDiagnosisMSQ, GraphEnhancedDiagnosisEmbedding
from model.cooccur_classifier import CooccurCosineClassifier

class DiseasePred(nn.Module):
    """(Documentation)"""
    def __init__(self, vocab_size, emb_dim, diag_adj=None, device=None, modules=None, config=None, rare_disease_mask=None, cooccur_graph=None):
        super(DiseasePred, self).__init__()
        print(f"Disease Prediction Model - Diag vocab: {vocab_size[0]}, Proc vocab: {vocab_size[1]}, Med vocab: {vocab_size[2]}")
        self.emb_dim = emb_dim
        self.device = device
        self.config = config if config is not None else {}
        self.voc_size = vocab_size  # (diag_size, proc_size, med_size)
        
        self.cooccur_graph = cooccur_graph
        if cooccur_graph is not None and device is not None:
            if hasattr(cooccur_graph, 'to'):
                self.cooccur_graph = cooccur_graph.to(device)
            elif isinstance(cooccur_graph, dict):
                for k, v in cooccur_graph.items():
                    if isinstance(v, torch.Tensor):
                        cooccur_graph[k] = v.to(device)


        if modules is not None:
            self.ehr_atte = modules[0] if len(modules) > 0 else config.get('EHR_ATTE', True)
            self.ehr_para = modules[1] if len(modules) > 1 else (config.get('EHR_patch_encoder', 'attn'), config.get('EHR_inter_model', 'transformer'))
        else:
            self.ehr_atte = config.get('EHR_ATTE', True)
            self.ehr_para = (config.get('EHR_patch_encoder', 'attn'), config.get('EHR_inter_model', 'transformer'))

        if self.ehr_atte:
            print('EHR Dual Attention=================')
            use_cnn = self.config.get('USE_CNN', False)
            cnn_kernel = self.config.get('CNN_kernel_size', 3)
            if use_cnn:
                print(f'  [+] 使用1D-CNN (kernel_size={cnn_kernel}) 提取局部时序特征')
            
            patch_encoder_config = self.config.get('patch_encoder_params', {})
            self.diag_encoder = EHREncoder(
                self.emb_dim, 
                vocab_size=vocab_size[0],
                patch_encoder=self.ehr_para[0], 
                inter_model=self.ehr_para[1],
                use_cnn=use_cnn, 
                cnn_kernel_size=cnn_kernel,
                config={'patch_encoder_params': patch_encoder_config}
            )
            self.proc_encoder = EHREncoder(
                self.emb_dim, 
                vocab_size=vocab_size[1], 
                patch_encoder=self.ehr_para[0], 
                inter_model=self.ehr_para[1],
                use_cnn=use_cnn, 
                cnn_kernel_size=cnn_kernel,
                config={'patch_encoder_params': patch_encoder_config}
            )
            self.med_encoder = EHREncoder(
                self.emb_dim, 
                vocab_size=vocab_size[2], 
                patch_encoder=self.ehr_para[0], 
                inter_model=self.ehr_para[1],
                use_cnn=use_cnn, 
                cnn_kernel_size=cnn_kernel,
                config={'patch_encoder_params': patch_encoder_config}
            )
            print('  [+] 已添加药物编码器用于历史信息利用')
        else:
            print('EHR ori process =====================')
            self.diagnose_emb = nn.Embedding(vocab_size[0], emb_dim)
            self.procedure_emb = nn.Embedding(vocab_size[1], emb_dim)
            self.med_emb = nn.Embedding(vocab_size[2], emb_dim)
            self.dropout = nn.Dropout(p=0.5, inplace=False)
            self.diagnose_encoder = nn.GRU(emb_dim, emb_dim, batch_first=True)
            self.procedure_encoder = nn.GRU(emb_dim, emb_dim, batch_first=True)
            self.med_encoder_ori = nn.GRU(emb_dim, emb_dim, batch_first=True)
            print('  [+] 已添加药物编码器用于历史信息利用')
        
        self.query = nn.Sequential(nn.ReLU(), nn.Linear(3 * emb_dim, emb_dim))

        self.diag_emb_id = nn.Embedding(vocab_size[0], emb_dim)
        
        self.use_diag_vq = config.get('USE_DIAG_VQ', False)
        self.use_graph_enhance = config.get('USE_GRAPH_ENHANCE', False) and diag_adj is not None
        self.use_conditional_vq = config.get('USE_CONDITIONAL_VQ', False)
        
        if self.use_graph_enhance:
            print('  [+] 启用疾病图增强（共现图）')
            self.graph_enhancer = GraphEnhancedDiagnosisEmbedding(
                diag_adj, emb_dim, 
                num_layers=config.get('GRAPH_NUM_LAYERS', 2)
            )
        else:
            self.graph_enhancer = None
        
        if self.use_diag_vq:
            print('  [+] 启用诊断多尺度量化')
            vq_config = config.get('diag_vq', {})
            Cq = vq_config.get('Cq', 32)
            Vq = vq_config.get('Vq', 64)
            num_scales = vq_config.get('num_scales', 4)
            using_znorm = vq_config.get('using_znorm', True)
            beta = vq_config.get('beta', 0.25)
            dropout = vq_config.get('dropout', 0.1)
            use_layer_norm = vq_config.get('use_layer_norm', True)
            residual_scale = vq_config.get('residual_scale', 0.5)
            
            if self.use_conditional_vq:
                print('    [+] 使用条件量化（罕见/常见疾病）')
                Vq_common = vq_config.get('Vq_common', 128)
                Vq_rare = vq_config.get('Vq_rare', 64)
                rare_loss_weight = vq_config.get('rare_loss_weight', 2.0)
                
                use_dynamic_beta = vq_config.get('use_dynamic_beta', False)
                beta_warmup_epochs = vq_config.get('beta_warmup_epochs', 10)
                beta_min = vq_config.get('beta_min', 0.1)
                beta_max = vq_config.get('beta_max', 1.0)
                beta_usage_factor = vq_config.get('beta_usage_factor', 0.5)
                
                use_ema_codebook = vq_config.get('use_ema_codebook', False)
                ema_decay = vq_config.get('ema_decay', 0.99)
                use_frequency_weighted_ema = vq_config.get('use_frequency_weighted_ema', False)
                
                use_dead_codebook_revival = vq_config.get('use_dead_codebook_revival', False)
                dead_codebook_threshold = vq_config.get('dead_codebook_threshold', 300)
                
                use_learnable_residual = vq_config.get('use_learnable_residual', False)
                use_gated_residual = vq_config.get('use_gated_residual', False)
                
                self.conditional_diag_msq = ConditionalDiagnosisMSQ(
                    emb_dim, Cq, Vq_common, Vq_rare, num_scales,
                    rare_loss_weight, using_znorm, beta, dropout,
                    use_layer_norm, residual_scale,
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
                self.diag_msq = None
                
                if rare_disease_mask is not None:
                    self.rare_disease_mask = rare_disease_mask.to(device) if device else rare_disease_mask
                else:
                    self.rare_disease_mask = None
                self.rare_threshold = vq_config.get('rare_threshold', 0.8)
            else:
                use_dynamic_beta = vq_config.get('use_dynamic_beta', False)
                beta_warmup_epochs = vq_config.get('beta_warmup_epochs', 10)
                beta_min = vq_config.get('beta_min', 0.1)
                beta_max = vq_config.get('beta_max', 1.0)
                beta_usage_factor = vq_config.get('beta_usage_factor', 0.5)
                
                use_ema_codebook = vq_config.get('use_ema_codebook', False)
                ema_decay = vq_config.get('ema_decay', 0.99)
                use_frequency_weighted_ema = vq_config.get('use_frequency_weighted_ema', False)
                
                use_dead_codebook_revival = vq_config.get('use_dead_codebook_revival', False)
                dead_codebook_threshold = vq_config.get('dead_codebook_threshold', 300)
                
                use_learnable_residual = vq_config.get('use_learnable_residual', False)
                use_gated_residual = vq_config.get('use_gated_residual', False)
                
                scale_codebook_sizes = vq_config.get('scale_codebook_sizes', [])
                use_adaptive_scales = vq_config.get('use_adaptive_scales', False) and len(scale_codebook_sizes) > 0
                
                self.diag_msq = DiagnosisMSQ1D(
                    emb_dim, Cq, Vq, using_znorm, beta, num_scales,
                    dropout, use_layer_norm, residual_scale,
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
                    use_gated_residual=use_gated_residual,
                    scale_codebook_sizes=scale_codebook_sizes if use_adaptive_scales else []
                )
                self.conditional_diag_msq = None
                self.rare_disease_mask = None
        else:
            self.diag_msq = None
            self.conditional_diag_msq = None
            self.rare_disease_mask = None

        self.use_new_diag_head = self.config.get('USE_NEW_DIAG_HEAD', True)
        self.use_cooccur_classifier = self.config.get('USE_COOCCUR_CLASSIFIER', False)
        
        if self.use_cooccur_classifier:
            print('  [+] 启用共现增强的Cosine分类器')
            cooccur_config = self.config.get('cooccur_classifier', {})
            temperature_init = cooccur_config.get('temperature_init', 1.0)
            cooccur_gnn_layers = cooccur_config.get('gnn_layers', 2)
            know_mask_rate = cooccur_config.get('know_mask_rate', 0.0)
            
            self.cooccur_classifier = CooccurCosineClassifier(
                emb_dim, vocab_size[0],
                temperature_init=temperature_init,
                cooccur_gnn_layers=cooccur_gnn_layers,
                know_mask_rate=know_mask_rate
            )
            self.query_proj = nn.Linear(emb_dim, emb_dim)
            self.diag_output = None
            self.diag_layernorm = None
        else:
            self.cooccur_classifier = None
            self.query_proj = nn.Linear(emb_dim, emb_dim)
            self.logit_temperature = float(self.config.get('LOGIT_TEMPERATURE', 1.0))
            if not self.use_new_diag_head:
                self.diag_output = nn.Linear(vocab_size[0], vocab_size[0])
                self.diag_layernorm = nn.LayerNorm(vocab_size[0])
            else:
                self.diag_output = None
                self.diag_layernorm = None
        
        self.use_seq_encoder = self.config.get('FASEFORMER', False)
        if self.use_seq_encoder:
            print('使用序列编码器========================')
            self.seq_encoder = Fastformer(dim = 3*self.emb_dim, decode_dim = self.emb_dim)

        self.enable_timing = self.config.get('ENABLE_MODEL_TIMING', False)

        self.use_pretrained_drug_emb = self.config.get('USE_PRETRAINED_DRUG_EMB', False)
        self.pretrained_drug_emb_path = self.config.get('PRETRAINED_DRUG_EMB_PATH', None)
        self.pretrained_drug_emb = None
        
        if self.use_pretrained_drug_emb and self.pretrained_drug_emb_path:
            print('=' * 60)
            print('使用预训练药物嵌入增强疾病预测')
            print(f'  嵌入路径: {self.pretrained_drug_emb_path}')
            pretrained_result = self._load_pretrained_drug_emb(
                self.pretrained_drug_emb_path,
                vocab_size[2],  # med_voc_size
                emb_dim,
                device
            )
            
            if isinstance(pretrained_result, tuple):
                self.pretrained_drug_emb, pretrained_emb_dim = pretrained_result
                print(f'  创建维度映射层: {pretrained_emb_dim} -> {emb_dim}')
                self.drug_emb_proj = nn.Linear(pretrained_emb_dim, emb_dim).to(device)
                nn.init.xavier_uniform_(self.drug_emb_proj.weight)
                nn.init.zeros_(self.drug_emb_proj.bias)
                self.use_drug_emb_proj = True
            elif pretrained_result is not None:
                self.pretrained_drug_emb = pretrained_result
                self.drug_emb_proj = None
                self.use_drug_emb_proj = False
            else:
                self.pretrained_drug_emb = None
                self.drug_emb_proj = None
                self.use_drug_emb_proj = False
            
            if self.pretrained_drug_emb is not None:
                self.drug_emb_fusion = self.config.get('DRUG_EMB_FUSION', 'weighted')  # replace/concat/weighted
                self.drug_aggregation = self.config.get('DRUG_AGGREGATION', 'sum')  # sum/mean/attention
                
                if self.drug_emb_fusion == 'concat':
                    print(f'  融合方式: 拼接融合 (concat)')
                elif self.drug_emb_fusion == 'weighted':
                    init_weight = self.config.get('PRETRAINED_DRUG_WEIGHT', 0.7)
                    self.drug_emb_weight = nn.Parameter(torch.tensor(init_weight))
                    print(f'  融合方式: 加权融合 (初始权重={init_weight:.2f})')
                else:
                    print(f'  融合方式: 直接替换 (replace)')
                
                print(f'  聚合方式: {self.drug_aggregation}')
            print('=' * 60)
        elif self.use_pretrained_drug_emb:
            print('⚠️  警告: 启用了预训练嵌入但未提供路径，将使用标准嵌入')

        self.init_weights()


    def _load_pretrained_drug_emb(self, emb_path, med_voc_size, emb_dim, device):
        """(Documentation)"""
        import dill
        
        print(f'  正在加载预训练药物嵌入...')
        
        try:
            with open(emb_path, 'rb') as f:
                data = dill.load(f)
                
                if isinstance(data, dict):
                    if 'drug_emb_final' in data:
                        emb = torch.tensor(data['drug_emb_final'], dtype=torch.float32)
                    elif 'drug_emb' in data:
                        emb = torch.tensor(data['drug_emb'], dtype=torch.float32)
                    else:
                        emb = torch.tensor(list(data.values())[0], dtype=torch.float32)
                else:
                    emb = torch.tensor(data, dtype=torch.float32)
            
            if emb.dim() == 2:
                if emb.size(0) != med_voc_size:
                    print(f'  警告: 嵌入数量不匹配 (期望{med_voc_size}, 实际{emb.size(0)})')
                    if emb.size(0) > med_voc_size:
                        emb = emb[:med_voc_size, :]
                    else:
                        padding = torch.zeros(med_voc_size - emb.size(0), emb.size(1))
                        emb = torch.cat([emb, padding], dim=0)
                
                emb = emb.to(device)
                pretrained_emb_dim = emb.size(1)
                
                if pretrained_emb_dim != emb_dim:
                    print(f'  警告: 嵌入维度不匹配 (期望{emb_dim}, 实际{pretrained_emb_dim})')
                    print(f'  将添加线性映射层: {pretrained_emb_dim} -> {emb_dim}')
                    return emb, pretrained_emb_dim
                else:
                    print(f'  ✅ 成功加载: {emb.shape}')
                    
                    if self.config.get('FREEZE_PRETRAINED_DRUG_EMB', False):
                        emb.requires_grad = False
                        print('  🔒 已冻结预训练药物嵌入（不参与训练）')
                    
                    return emb
            else:
                raise ValueError(f'期望2D嵌入矩阵，但得到{emb.dim()}D张量')
            
        except Exception as e:
            print(f'  ❌ 加载预训练嵌入失败: {e}')
            print('  将使用标准药物嵌入')
            return None
    
    def _encode_med_with_pretrained(self, med_patches):
        """(Documentation)"""
        device = next(self.parameters()).device
        patch_embs = []
        
        for med_ids in med_patches:
            if len(med_ids) == 0:
                patch_emb = torch.zeros(1, 1, self.emb_dim).to(device)
            else:
                med_emb = self.pretrained_drug_emb[med_ids]  # (len(med_ids), pretrained_dim)
                if self.use_drug_emb_proj:
                    med_emb = self.drug_emb_proj(med_emb)  # (len(med_ids), emb_dim)
                
                if self.drug_aggregation == 'sum':
                    patch_emb = med_emb.sum(dim=0, keepdim=True).unsqueeze(0)  # (1, 1, dim)
                elif self.drug_aggregation == 'mean':
                    patch_emb = med_emb.mean(dim=0, keepdim=True).unsqueeze(0)  # (1, 1, dim)
                else:  # attention
                    query = torch.ones(1, 1, self.emb_dim).to(device)
                    scores = torch.matmul(query, med_emb.T)  # (1, 1, len(med_ids))
                    attn_weights = F.softmax(scores, dim=-1)
                    patch_emb = torch.matmul(attn_weights, med_emb).unsqueeze(0)  # (1, 1, dim)
            
            patch_embs.append(patch_emb)
        
        med_seq_emb = torch.cat(patch_embs, dim=1)  # (1, seq, dim)
        return med_seq_emb
    
    def init_weights(self):
        """Initialize weights."""
        initrange = 0.1
        # nn.init.xavier_uniform_(self.query.weight)
        # nn.init.xavier_uniform_(self.diagnose_emb.weight)
        # nn.init.xavier_uniform_(self.procedure_emb.weight)
        # nn.init.xavier_uniform_(self.sub_embed.weight)
        # nn.init.xavier_uniform_(self.drug_emb_id.weight)
        def _init_weights(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if isinstance(m, nn.Linear) and m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)
            elif isinstance(m, nn.Embedding):
                nn.init.xavier_uniform_(m.weight)
        self.apply(_init_weights)
    
    def _normalize_dim(self, tensor, target_dim):
        """(Documentation)"""
        current_dim = tensor.dim()
        if current_dim > target_dim:
            for _ in range(current_dim - target_dim):
                tensor = tensor.squeeze(0)
        elif current_dim < target_dim:
            for _ in range(target_dim - current_dim):
                tensor = tensor.unsqueeze(0)
        return tensor
    
    def _encode_patient_sequence(self, input):
        """(Documentation)"""
        if self.ehr_atte:
            diag_patches = [adm[0] for adm in input]
            proc_patches = [adm[1] for adm in input]
            med_patches = [adm[2] for adm in input] if len(input[0]) > 2 else [[] for _ in input]
            diag_seq_emb = self.diag_encoder(diag_patches)  # (1, seq, dim)
            proc_seq_emb = self.proc_encoder(proc_patches)  # (1, seq, dim)
            
            if self.pretrained_drug_emb is not None:
                med_seq_emb_pretrained = self._encode_med_with_pretrained(med_patches)  # (1, seq, dim)
                
                if self.drug_emb_fusion == 'replace':
                    med_seq_emb = med_seq_emb_pretrained
                elif self.drug_emb_fusion == 'concat':
                    med_seq_emb_original = self.med_encoder(med_patches)  # (1, seq, dim)
                    med_seq_emb_concat = torch.cat([med_seq_emb_pretrained, med_seq_emb_original], dim=-1)  # (1, seq, 2*dim)
                    if not hasattr(self, 'med_emb_proj'):
                        self.med_emb_proj = nn.Linear(2 * self.emb_dim, self.emb_dim).to(self.device)
                    med_seq_emb = self.med_emb_proj(med_seq_emb_concat)  # (1, seq, dim)
                else:  # weighted
                    med_seq_emb_original = self.med_encoder(med_patches)  # (1, seq, dim)
                    weight = torch.sigmoid(self.drug_emb_weight)
                    med_seq_emb = weight * med_seq_emb_pretrained + (1 - weight) * med_seq_emb_original
            else:
                med_seq_emb = self.med_encoder(med_patches)  # (1, seq, dim)
            
            diag_seq_emb = self._normalize_dim(diag_seq_emb, 2)  # (seq, dim)
            proc_seq_emb = self._normalize_dim(proc_seq_emb, 2)  # (seq, dim)
            med_seq_emb = self._normalize_dim(med_seq_emb, 2)  # (seq, dim)
        else:
            def sum_embedding(embedding): 
                return embedding.sum(dim=1).unsqueeze(dim=0)  # (1,1,dim)
            diag_seq = []
            proc_seq = []
            med_seq = []
            for adm in input:
                diag = sum_embedding(self.dropout(self.diagnose_emb(
                    torch.LongTensor(adm[0]).unsqueeze(dim=0).to(self.device))))
                proc = sum_embedding(self.dropout(self.procedure_emb(
                    torch.LongTensor(adm[1]).unsqueeze(dim=0).to(self.device))))
                med_codes = adm[2] if len(adm) > 2 else []
                if len(med_codes) > 0:
                    if self.pretrained_drug_emb is not None:
                        med_emb_pretrained = self.pretrained_drug_emb[med_codes]  # (len(med_codes), pretrained_dim)
                        if self.use_drug_emb_proj:
                            med_emb_pretrained = self.drug_emb_proj(med_emb_pretrained)  # (len(med_codes), emb_dim)
                        
                        if self.drug_aggregation == 'sum':
                            med_pretrained = med_emb_pretrained.sum(dim=0, keepdim=True).unsqueeze(0)  # (1, 1, dim)
                        elif self.drug_aggregation == 'mean':
                            med_pretrained = med_emb_pretrained.mean(dim=0, keepdim=True).unsqueeze(0)  # (1, 1, dim)
                        else:  # attention
                            query = torch.ones(1, 1, self.emb_dim).to(self.device)
                            scores = torch.matmul(query, med_emb_pretrained.T)
                            attn_weights = F.softmax(scores, dim=-1)
                            med_pretrained = torch.matmul(attn_weights, med_emb_pretrained).unsqueeze(0)
                        
                        if self.drug_emb_fusion == 'replace':
                            med = med_pretrained
                        elif self.drug_emb_fusion == 'concat':
                            med_original = sum_embedding(self.dropout(self.med_emb(
                                torch.LongTensor(med_codes).unsqueeze(dim=0).to(self.device))))
                            med_concat = torch.cat([med_pretrained, med_original], dim=-1)
                            if not hasattr(self, 'med_emb_proj'):
                                self.med_emb_proj = nn.Linear(2 * self.emb_dim, self.emb_dim).to(self.device)
                            med = self.med_emb_proj(med_concat)
                        else:  # weighted
                            med_original = sum_embedding(self.dropout(self.med_emb(
                                torch.LongTensor(med_codes).unsqueeze(dim=0).to(self.device))))
                            weight = torch.sigmoid(self.drug_emb_weight)
                            med = weight * med_pretrained + (1 - weight) * med_original
                    else:
                        med = sum_embedding(self.dropout(self.med_emb(
                            torch.LongTensor(med_codes).unsqueeze(dim=0).to(self.device))))
                else:
                    med = torch.zeros(1, 1, self.emb_dim).to(self.device)
                diag_seq.append(diag)
                proc_seq.append(proc)
                med_seq.append(med)
            diag_seq = torch.cat(diag_seq, dim=1)  # (1,seq,dim)
            proc_seq = torch.cat(proc_seq, dim=1)  # (1,seq,dim)
            med_seq = torch.cat(med_seq, dim=1)  # (1,seq,dim)
            diag_seq_emb, _ = self.diagnose_encoder(diag_seq)
            proc_seq_emb, _ = self.procedure_encoder(proc_seq)
            med_seq_emb, _ = self.med_encoder_ori(med_seq)
            diag_seq_emb = self._normalize_dim(diag_seq_emb, 2)  # (seq, dim)
            proc_seq_emb = self._normalize_dim(proc_seq_emb, 2)  # (seq, dim)
            med_seq_emb = self._normalize_dim(med_seq_emb, 2)  # (seq, dim)
        return diag_seq_emb, proc_seq_emb, med_seq_emb
    
    def _compute_patient_query(self, diag_seq_emb, proc_seq_emb, med_seq_emb):
        """(Documentation)"""
        use_enhanced_query = self.config.get('USE_ENHANCED_QUERY', False)
        
        if self.use_seq_encoder:
            diag_seq_emb = self._normalize_dim(diag_seq_emb, 3)  # (1, seq, dim)
            proc_seq_emb = self._normalize_dim(proc_seq_emb, 3)  # (1, seq, dim)
            med_seq_emb = self._normalize_dim(med_seq_emb, 3)  # (1, seq, dim)
            patient_repr = torch.cat([diag_seq_emb, proc_seq_emb, med_seq_emb], dim=-1)  # (1,seq, dim*3)
            seq_len = patient_repr.size(1)
            mask = torch.ones(1, seq_len, dtype=torch.bool, device=self.device)
            his_query = self.seq_encoder(patient_repr, mask).squeeze(0)  # (seq_len, emb_dim)
        else:
            diag_seq_emb = self._normalize_dim(diag_seq_emb, 2)  # (seq, dim)
            proc_seq_emb = self._normalize_dim(proc_seq_emb, 2)  # (seq, dim)
            med_seq_emb = self._normalize_dim(med_seq_emb, 2)  # (seq, dim)
            
            if use_enhanced_query:
                if not hasattr(self, 'enhanced_query_attn'):
                    from torch.nn import MultiheadAttention
                    self.enhanced_query_attn = MultiheadAttention(
                        embed_dim=self.emb_dim, num_heads=4, batch_first=True
                    ).to(self.device)
                    self.enhanced_query_fusion = nn.Linear(3 * self.emb_dim, self.emb_dim).to(self.device)
                
                seq_len = diag_seq_emb.size(0)
                diag_seq_emb = diag_seq_emb.unsqueeze(0)  # (1, seq, dim)
                proc_seq_emb = proc_seq_emb.unsqueeze(0)  # (1, seq, dim)
                med_seq_emb = med_seq_emb.unsqueeze(0)  # (1, seq, dim)
                
                fused_emb, _ = self.enhanced_query_attn(
                    diag_seq_emb, 
                    torch.cat([proc_seq_emb, med_seq_emb], dim=1), 
                    torch.cat([proc_seq_emb, med_seq_emb], dim=1)
                )  # (1, seq, dim)
                
                patient_repr = torch.cat([fused_emb, proc_seq_emb, med_seq_emb], dim=-1)  # (1, seq, 3*dim)
                his_query = self.enhanced_query_fusion(patient_repr).squeeze(0)  # (seq, dim)
            else:
                patient_repr = torch.cat([diag_seq_emb, proc_seq_emb, med_seq_emb], dim=-1)  # (seq, dim*3)
                his_query = self.query(patient_repr)  # (seq, dim)
        return his_query
    
    def _compute_global_context(self, query, diag_emb):
        """(Documentation)"""
        global_weights = F.softmax(query @ diag_emb.T, dim=-1)  # (1, diag_voc_size)
        global_context = global_weights @ diag_emb  # (1, emb_dim)
        return global_context
    
    def _compute_diag_prediction(self, query, diag_emb):
        """(Documentation)"""
        q = self.query_proj(query)
        
        if self.use_cooccur_classifier and self.cooccur_classifier is not None:
            logits = self.cooccur_classifier(q, diag_emb, self.cooccur_graph)
        else:
            logits = torch.mm(q, diag_emb.T)  # (1, diag_voc_size)
            temp = max(self.logit_temperature, 1e-6)
            logits = logits / temp
        
        return logits


    def forward(self, input):
        """(Documentation)"""
        diag_seq_emb, proc_seq_emb, med_seq_emb = self._encode_patient_sequence(input)
        
        his_query = self._compute_patient_query(diag_seq_emb, proc_seq_emb, med_seq_emb)
        query = his_query[-1:, :]
        
        diag_emb = self.diag_emb_id.weight  # (diag_voc_size, emb_dim)
        vq_loss = None
        
        if self.use_graph_enhance and self.graph_enhancer is not None:
            diag_emb = self.graph_enhancer(diag_emb, device=self.device)
        
        if self.use_diag_vq:
            if self.use_conditional_vq and self.conditional_diag_msq is not None:
                if self.rare_disease_mask is None:
                    self.rare_disease_mask = torch.zeros(
                        diag_emb.size(0), dtype=torch.bool, device=diag_emb.device
                    )
                diag_emb_vq, vq_loss = self.conditional_diag_msq(diag_emb, self.rare_disease_mask)
                diag_emb = diag_emb_vq + diag_emb
            elif self.diag_msq is not None:
                diag_emb_vq, vq_losses = self.diag_msq(diag_emb)
                diag_emb = diag_emb_vq + diag_emb
                vq_loss = vq_losses.get("total", None) if isinstance(vq_losses, dict) else None
        
        logits = self._compute_diag_prediction(query, diag_emb)  # (1, diag_voc_size)

        result = logits  # (1, diag_voc_size)
        
        dummy_rate = torch.tensor(0.0).to(self.device)
        
        if vq_loss is not None:
            return result, dummy_rate, vq_loss
        else:
            return result, dummy_rate, None


