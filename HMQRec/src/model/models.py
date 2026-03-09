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
from model.modules import Fastformer,EHREncoder,SubGraphNetwork

class DrugRec(nn.Module):
    DDI_RATE_SCALE = 0.0005
    
    def __init__(self, vocab_size, emb_dim, drug_smile, smile_sub, ddi_matrix, structure_matrix, device, modules, config=None):
        super(DrugRec, self).__init__()
        print(vocab_size[-2], vocab_size[-1])
        self.emb_dim = emb_dim
        self.device = device
        self.config = config if config is not None else {}
        self.voc_size = vocab_size

        # sub-modules
        self.drug_vq = modules[0]
        self.vq_para = modules[2]
        self.ehr_atte = modules[1]
        self.ehr_para = modules[3]

        if self.ehr_atte:
            print('EHR Dual Attention=================')
            patch_encoder_config = self.config.get('patch_encoder_params', {})
            self.diag_encoder = EHREncoder(
                self.emb_dim, 
                vocab_size=vocab_size[0],
                patch_encoder=self.ehr_para[0], 
                inter_model=self.ehr_para[1],
                config={'patch_encoder_params': patch_encoder_config}
            )
            self.proc_encoder = EHREncoder(
                self.emb_dim, 
                vocab_size=vocab_size[1], 
                patch_encoder=self.ehr_para[0], 
                inter_model=self.ehr_para[1],
                config={'patch_encoder_params': patch_encoder_config}
            )
            self.med_encoder = EHREncoder(
                self.emb_dim, 
                vocab_size=vocab_size[2], 
                patch_encoder=self.ehr_para[0], 
                inter_model=self.ehr_para[1],
                config={'patch_encoder_params': patch_encoder_config}
            )
            print('  [+] 已添加药物序列编码器（多层次编码）')
        else:
            print('EHR ori process =====================')
            self.diagnose_emb = nn.Embedding(vocab_size[0], emb_dim)
            self.procedure_emb = nn.Embedding(vocab_size[1], emb_dim)
            self.medication_emb = nn.Embedding(vocab_size[2], emb_dim)
            self.dropout = nn.Dropout(p=0.5, inplace=False)
            self.diagnose_encoder = nn.GRU(emb_dim, emb_dim, batch_first=True)
            self.procedure_encoder = nn.GRU(emb_dim, emb_dim, batch_first=True)
            self.medication_encoder = nn.GRU(emb_dim, emb_dim, batch_first=True)
            print('  [+] 已添加药物序列编码器（GRU）')

        self.drug_smile = drug_smile # matrix
        self.smile_sub = smile_sub # matrix
        self.drug_sub_martix = (self.drug_smile @ self.smile_sub).bool().float()
        self.sub_embed = nn.Embedding(vocab_size[-1], emb_dim).to(self.device)

        # # graph embedding
        self.graph_network = SubGraphNetwork(self.sub_embed, emb_dim,self.drug_smile.shape[1], self.drug_vq, self.vq_para, config=self.config).to(self.device)
        self.stru = structure_matrix
        self.drug_output = nn.Linear(vocab_size[2], vocab_size[2])
        self.drug_layernorm = nn.LayerNorm(vocab_size[2])

        # ddi
        self.ddi_matrix = ddi_matrix

        self.drug_emb_id = nn.Embedding(self.drug_smile.shape[0], self.emb_dim)
        
        self.use_history_query = self.config.get('USE_HISTORY_QUERY', True)
        if self.use_history_query:
            print('使用历史查询融合=================')
            self.hist_query_fusion = nn.Sequential(
                nn.Linear(emb_dim, emb_dim),
                nn.ReLU(),
                nn.Linear(emb_dim, emb_dim)
            )
        else:
            print('仅使用当前查询（不使用历史查询）=================')
        
        self.use_seq_encoder = self.config.get('FASEFORMER', False)
        if self.use_seq_encoder:
            print('使用序列编码器========================')
            self.seq_encoder = Fastformer(dim = 3*self.emb_dim, decode_dim = self.emb_dim)
        else:
            self.query = nn.Sequential(nn.ReLU(), nn.Linear(3 * self.emb_dim, self.emb_dim))

        self.enable_timing = self.config.get('ENABLE_MODEL_TIMING', False)

        self.init_weights()
        
        self.to(self.device)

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
            med_patches = [adm[2] for adm in input]

            diag_seq_emb = self.diag_encoder(diag_patches)  # (1, seq, dim)
            proc_seq_emb = self.proc_encoder(proc_patches)  # (1, seq, dim)
            med_seq_emb = self.med_encoder(med_patches)

            diag_seq_emb = self._normalize_dim(diag_seq_emb, 2)  # (seq, dim)
            proc_seq_emb = self._normalize_dim(proc_seq_emb, 2)  # (seq, dim)
            med_seq_emb = self._normalize_dim(med_seq_emb, 2)
        else:
            def sum_embedding(embedding): 
                if embedding.size(0) == 0:
                    return torch.zeros(1, 1, self.emb_dim, device=self.device)
                return embedding.sum(dim=1).unsqueeze(dim=0)  # (1,1,dim)
            diag_seq = []
            proc_seq = []
            med_seq = []
            for adm in input:
                diag = sum_embedding(self.dropout(self.diagnose_emb(
                    torch.tensor(adm[0], dtype=torch.long, device=self.device).unsqueeze(dim=0))))
                proc = sum_embedding(self.dropout(self.procedure_emb(
                    torch.tensor(adm[1], dtype=torch.long, device=self.device).unsqueeze(dim=0))))
                if len(adm[2]) > 0:
                    med = sum_embedding(self.dropout(self.medication_emb(
                        torch.tensor(adm[2], dtype=torch.long, device=self.device).unsqueeze(dim=0))))
                else:
                    med = torch.zeros(1, 1, self.emb_dim, device=self.device)
                diag_seq.append(diag)
                proc_seq.append(proc)
                med_seq.append(med)
            diag_seq = torch.cat(diag_seq, dim=1)  # (1,seq,dim)
            proc_seq = torch.cat(proc_seq, dim=1)  # (1,seq,dim)
            med_seq = torch.cat(med_seq, dim=1)
            diag_seq_emb, _ = self.diagnose_encoder(diag_seq)
            proc_seq_emb, _ = self.procedure_encoder(proc_seq)
            med_seq_emb, _ = self.medication_encoder(med_seq)
            diag_seq_emb = self._normalize_dim(diag_seq_emb, 2)  # (seq, dim)
            proc_seq_emb = self._normalize_dim(proc_seq_emb, 2)  # (seq, dim)
            med_seq_emb = self._normalize_dim(med_seq_emb, 2)
        return diag_seq_emb, proc_seq_emb, med_seq_emb
    
    def _compute_patient_query(self, diag_seq_emb, proc_seq_emb, med_seq_emb):
        """(Documentation)"""
        if self.use_seq_encoder:
            diag_seq_emb = self._normalize_dim(diag_seq_emb, 3)  # (1, seq, dim)
            proc_seq_emb = self._normalize_dim(proc_seq_emb, 3)  # (1, seq, dim)
            med_seq_emb = self._normalize_dim(med_seq_emb, 3)
            patient_repr = torch.cat([diag_seq_emb, proc_seq_emb, med_seq_emb], dim=-1)
            seq_len = patient_repr.size(1)
            mask = torch.ones(1, seq_len, dtype=torch.bool, device=self.device)
            his_query = self.seq_encoder(patient_repr, mask).squeeze(0)  # (seq_len, emb_dim)
        else:
            diag_seq_emb = self._normalize_dim(diag_seq_emb, 2)  # (seq, dim)
            proc_seq_emb = self._normalize_dim(proc_seq_emb, 2)  # (seq, dim)
            med_seq_emb = self._normalize_dim(med_seq_emb, 2)
            patient_repr = torch.cat([diag_seq_emb, proc_seq_emb, med_seq_emb], dim=-1)
            his_query = self.query(patient_repr)  # (seq, dim)
        return his_query
    
    def _compute_global_context(self, query, drug_emb):
        """(Documentation)"""
        global_weights = F.softmax(query @ drug_emb.T, dim=-1)  # (1, med_voc_size)
        global_context = global_weights @ drug_emb  # (1, emb_dim)
        return global_context
    
    def _compute_drug_prediction(self, query, drug_emb):
        """(Documentation)"""
        drug_match = torch.sigmoid(torch.mm(query, drug_emb.T))  # (1, med_voc_size)
        return drug_match

    def generateEpsilon(self):
        return torch.randn(size=(self.emb_dim, ), device=self.device)

    def distribution(self, health_change, W_s, W_mu, W_sigma):
        """(Documentation)"""
        health_change = F.relu(W_s(health_change))
        mu_i, sigma_i = W_mu(health_change), torch.exp(W_sigma(health_change))
        epsilon = self.generateEpsilon()
        health_change = mu_i + epsilon * sigma_i
        return health_change

    def forward(self, input):
        """
        :param input: patient health [[[],[],[]], [[],[],[]]]
        :return: prob, ddi rate, vq_loss
        """
        diag_seq_emb, proc_seq_emb, med_seq_emb = self._encode_patient_sequence(input)
        
        his_query = self._compute_patient_query(diag_seq_emb, proc_seq_emb, med_seq_emb)
        
        query = his_query[-1:, :]
        
        drug_emb_vq, vq_loss = self.graph_network(
            [self.smile_sub, self.stru[0], self.stru[1], self.drug_smile], 
            self.drug_emb_id.weight
        ) 
        drug_emb = drug_emb_vq + self.drug_emb_id.weight
        
        drug_match = self._compute_drug_prediction(query, drug_emb)

        drug_match = self.drug_layernorm(drug_match + self.drug_output(drug_match))  # (1, med_voc_size)
        
        # calculate ddl
        neg_pred_prob = torch.sigmoid(drug_match) 
        neg_pred_prob = neg_pred_prob.t() * neg_pred_prob  # (voc_size, voc_size)
        ddi_rate = self.DDI_RATE_SCALE * neg_pred_prob.mul(self.ddi_matrix).sum()

        return drug_match, ddi_rate, vq_loss
