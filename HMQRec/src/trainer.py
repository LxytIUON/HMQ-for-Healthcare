#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2023/5/29 13:54
# @Author  : Anonymous
# @Site    : 
# @File    : trainer.py
# @Software: PyCharm

# #Desc:
import math
import dill
import torch
import os
import time
import datetime
import numpy as np
import torch.nn.functional as F
from collections import defaultdict
from utils import train_test_split, calculate_metrics, ddi_rate_score, llprint, Timer
from model.models import DrugRec

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    wandb = None
class DrugTrainer():
    def __init__(self, config, device, datasets, new_datasets):
        super(DrugTrainer, self).__init__()
        self.use_cuda = config["USE_CUDA"]
        self.device = device
        
        if self.use_cuda and device.type == 'cuda':
            gpu_id = device.index if device.index is not None else 0
            torch.cuda.set_device(gpu_id)
            print(f"[Trainer] 设置默认GPU为: {device}")
        self.ddi_adj, self.ddi_mask_H, self.data, self.molecule, self.voc = datasets
        self.drug_smile_matrix, self.smile_subs_matrix, self.smile_sub_voc, self.smile_sub_degree, self.smile_sub_recency = new_datasets

        self.root = config["ROOT"]
        self.task = config["TASK"]
        self.epochs = config["EPOCH"]
        if "MIII" in str(self.task):
            self.log_interval = 1000
        elif "MIV" in str(self.task):
            self.log_interval = 10000
        else:
            self.log_interval = 1000
        self.embed_dim = config["DIM"]
        self.batch_sz = config["BATCH"]
        self.lr = config["LR"]
        self.wd = config["WD"]
        self.ratio = config["RATIO"]

        self.target_ddi = config["DDI"]
        self.kp = config['KP']
        self.model_name = config["MODEL"]
        self.log = config['LOG']
        self.hist = config['HIST']

        self.drug_var = config['DRUG_VAR']
        self.vq_para = (config['VQ_patch'], config['VQ_Cq'], config['VQ_Vq'], config['VQ_znorm'], config['VQ_beta'])

        self.ehr_atte = config['EHR_ATTE']
        self.ehr_atte_para = (config['EHR_patch_encoder'], config['EHR_inter_model'])

        self.config = config

        self.use_wandb = WANDB_AVAILABLE and wandb.run is not None
        if self.use_wandb:
            print("✅ Wandb已启用，将记录训练指标")

        self.use_amp = config.get('USE_AMP', False)
        if self.use_amp:
            try:
                from torch.cuda.amp import autocast, GradScaler
                self.scaler = GradScaler()
                print("✅ 混合精度训练已启用（FP16）")
            except ImportError:
                print("⚠️  混合精度训练不可用（PyTorch版本可能过低）")
                self.use_amp = False
                self.scaler = None
        else:
            self.scaler = None

        self.result = {}

        self.get_data()

    def get_data(self):
        # voc
        self.diag_voc, self.pro_voc, self.med_voc = self.voc["diag_voc"], self.voc["pro_voc"], self.voc["med_voc"]
        self.smile_voc, self.sub_voc = self.smile_sub_voc['smile_voc'], self.smile_sub_voc['sub_voc']
        self.voc_size = (len(self.diag_voc.idx2word), len(self.pro_voc.idx2word), len(self.med_voc.idx2word), len(self.smile_voc), len(self.sub_voc))

        if self.use_cuda and self.device.type == 'cuda':
            gpu_id = self.device.index if self.device.index is not None else 0
            torch.cuda.set_device(gpu_id)
        
        self.drug_smile_matrix = torch.tensor(self.drug_smile_matrix, dtype=torch.float, device=self.device)
        self.smile_subs_matrix = torch.tensor(self.smile_subs_matrix, dtype=torch.float, device=self.device)
        self.smile_sub_recency = torch.tensor(self.smile_sub_recency, dtype=torch.float, device=self.device)
        self.smile_sub_degree = torch.tensor(self.smile_sub_degree, dtype=torch.float, device=self.device)
        self.ddi_adj = torch.tensor(self.ddi_adj, dtype=torch.float, device=self.device)
        
        if self.use_cuda:
            data_devices = [
                ('drug_smile_matrix', self.drug_smile_matrix.device),
                ('smile_subs_matrix', self.smile_subs_matrix.device),
                ('ddi_adj', self.ddi_adj.device),
            ]
            for name, dev in data_devices:
                if dev != self.device:
                    print(f"⚠️  警告: {name} 在错误的设备上: {dev}, 期望: {self.device}")
                else:
                    print(f"✅ {name} 在正确设备: {dev}")

        # train-test split
        split_point = int(len(self.data) * self.ratio)
        self.data_train, self.data_valid, self.data_test = train_test_split(self.data, split_point)



    def get_model(self):
        if self.use_cuda and self.device.type == 'cuda':
            gpu_id = self.device.index if self.device.index is not None else 0
            torch.cuda.set_device(gpu_id)
            current_default = torch.cuda.current_device()
            if current_default != gpu_id:
                print(f"⚠️  警告: 默认GPU设置失败! 期望: {gpu_id}, 实际: {current_default}")
                torch.cuda.set_device(gpu_id)
        
        model = DrugRec(self.voc_size, self.embed_dim, self.drug_smile_matrix, self.smile_subs_matrix, self.ddi_adj, (self.smile_sub_recency, self.smile_sub_degree), self.device, (self.drug_var, self.ehr_atte, self.vq_para, self.ehr_atte_para), config=self.config)
        
        model = model.to(self.device)
        for param in model.parameters():
            if param.device != self.device:
                param.data = param.data.to(self.device)
        
        if self.use_cuda:
            wrong_device_params = []
            for name, param in model.named_parameters():
                if param.device != self.device:
                    wrong_device_params.append((name, param.device))
            
            if wrong_device_params:
                print(f"⚠️  警告: 发现 {len(wrong_device_params)} 个参数在错误的设备上:")
                for name, dev in wrong_device_params[:5]:
                    print(f"    {name}: {dev} (期望: {self.device})")
                model = model.to(self.device)
                for param in model.parameters():
                    if param.device != self.device:
                        param.data = param.data.to(self.device)
            
            model_device = next(model.parameters()).device
            key_modules = []
            if hasattr(model, 'graph_network'):
                try:
                    key_modules.append(('graph_network', next(model.graph_network.parameters()).device))
                except:
                    pass
            if hasattr(model, 'drug_emb_id'):
                key_modules.append(('drug_emb_id', model.drug_emb_id.weight.device))
            if hasattr(model, 'diag_encoder'):
                try:
                    key_modules.append(('diag_encoder', next(model.diag_encoder.parameters()).device))
                except:
                    pass
            
            all_correct = True
            for name, mod_device in key_modules:
                if mod_device != self.device:
                    print(f"⚠️  警告: {name} 设备不匹配! 期望: {self.device}, 实际: {mod_device}")
                    all_correct = False
            
            if model_device != self.device:
                print(f"⚠️  警告: 模型主设备不匹配! 期望: {self.device}, 实际: {model_device}")
                all_correct = False
            
            if all_correct and not wrong_device_params:
                print(f"✅ 模型已加载到设备: {model_device}")
                gpu_id = self.device.index if self.device.index is not None else 0
                allocated = torch.cuda.memory_allocated(gpu_id) / 1024**2
                cached = torch.cuda.memory_reserved(gpu_id) / 1024**2
                print(f"   GPU {gpu_id} 显存: {allocated:.0f}MB 已分配, {cached:.0f}MB 已缓存")
            else:
                final_device = next(model.parameters()).device
                print(f"✅ 模型已强制移动到设备: {final_device}")
                gpu_id = final_device.index if final_device.index is not None else 0
                allocated = torch.cuda.memory_allocated(gpu_id) / 1024**2
                print(f"   GPU {gpu_id} 显存: {allocated:.0f}MB 已分配")
        
        model.graph_network.precompute_structure_features(
            self.smile_subs_matrix,
            self.smile_sub_recency,
            self.smile_sub_degree
        )
        
        if hasattr(model.graph_network, 'precompute_smile_representations'):
            model.graph_network.precompute_smile_representations(
                self.smile_subs_matrix,
                self.smile_sub_recency,
                self.smile_sub_degree
            )
        
        if self.config.get('USE_TORCH_COMPILE', False):
            try:
                if hasattr(torch, 'compile'):
                    print("正在编译模型（torch.compile）...")
                    model.graph_network = torch.compile(model.graph_network, mode='reduce-overhead')
                    if hasattr(model, 'diag_encoder'):
                        model.diag_encoder = torch.compile(model.diag_encoder, mode='reduce-overhead')
                    if hasattr(model, 'proc_encoder'):
                        model.proc_encoder = torch.compile(model.proc_encoder, mode='reduce-overhead')
                    if hasattr(model, 'med_encoder'):
                        model.med_encoder = torch.compile(model.med_encoder, mode='reduce-overhead')
                    print("✅ 模型编译完成")
                else:
                    print("⚠️  torch.compile不可用（需要PyTorch 2.0+）")
            except Exception as e:
                print(f"⚠️  torch.compile失败: {e}，继续使用未编译版本")
        
        if hasattr(model.graph_network, 'precompute_smile_representations'):
            model.graph_network.precompute_smile_representations(
                self.smile_subs_matrix,
                self.smile_sub_recency,
                self.smile_sub_degree
            )
        
        if self.use_wandb:
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            wandb.config.update({
                "model/total_parameters": total_params,
                "model/trainable_parameters": trainable_params,
            })
            
            model_config = {
                "drug_vq": self.drug_var,
                "ehr_atte": self.ehr_atte,
                "ehr_patch_encoder": self.ehr_atte_para[0] if self.ehr_atte else None,
                "ehr_inter_model": self.ehr_atte_para[1] if self.ehr_atte else None,
                "use_fastformer": self.config.get('FASEFORMER', False),
                "use_improved_query": True,
            }
            wandb.config.update({"model_modules": model_config})
            
            if self.config.get('wandb', {}).get('watch_model', False):
                wandb.watch(model, log='all', log_freq=100)
        
        return model

    def get_opt(self, model):
        optimizer = torch.optim.AdamW(params=model.parameters(), lr=self.lr, weight_decay=self.wd)

        warmup_epochs = 5
        warmup_ratio = 0.1
        min_lr = 1e-6
        
        def warmup_lambda(epoch):
            if warmup_epochs == 0:
                return 1.0
            if epoch < warmup_epochs:
                return warmup_ratio + (1.0 - warmup_ratio) * (epoch / warmup_epochs)
            return 1.0

        warmup_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=warmup_lambda)

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs, eta_min=min_lr)
        return optimizer, warmup_scheduler, scheduler

    def train(self, model, data, criterion, optimizer, epoch):
        print('Training Epoch {}:'.format(epoch))
        model.train()
        
        freeze_after = self.config.get('VQ_FREEZE_AFTER_EPOCHS', -1)
        replace_after = self.config.get('VQ_REPLACE_WITH_SIMPLE_AFTER_EPOCHS', -1)
        
        if replace_after > 0 and epoch == replace_after:
            if hasattr(model, 'graph_network') and hasattr(model.graph_network, 'replace_vq_with_simple'):
                if model.graph_network.replace_vq_with_simple():
                    print(f"  ✅ VQ模块已替换为简单编码器")
                    optimizer = torch.optim.AdamW(
                        params=[p for p in model.parameters() if p.requires_grad],
                        lr=self.lr,
                        weight_decay=self.wd
                    )
        
        if freeze_after > 0 and epoch == freeze_after:
            if hasattr(model, 'graph_network') and hasattr(model.graph_network, 'freeze_vq_module'):
                if model.graph_network.freeze_vq_module():
                    print(f"  ✅ VQ模块已冻结")
                    optimizer = torch.optim.AdamW(
                        params=[p for p in model.parameters() if p.requires_grad],
                        lr=self.lr,
                        weight_decay=self.wd
                    )
        
        optimizer_updated = False
        if epoch == 0 or (freeze_after > 0 and epoch == freeze_after) or (replace_after > 0 and epoch == replace_after):
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            total_params = sum(p.numel() for p in model.parameters())
            print(f"  模型参数: 总参数={total_params:,}, 可训练={trainable_params:,} ({100*trainable_params/total_params:.1f}%)")
            if (freeze_after > 0 and epoch == freeze_after) or (replace_after > 0 and epoch == replace_after):
                optimizer_updated = True

        ddi_losses_epoch = []
        epoch_losses = {
            "bce": [],
            "multi": [],
            "ddi": [],
            "total": [],
            "cur_ddi": [],
            "avg_ddi": [],
            "vq_recon": [],
            "vq_codebook": [],
            "vq_commit": [],
            "vq_total": [],
            "vq_usage": [],
        }
        
        last_logs = {
            "bce": 0.0, "multi": 0.0, "ddi": 0.0,
            "vq_recon": 0.0, "vq_codebook": 0.0, "vq_commit": 0.0, "vq_total": 0.0,
            "vq_usage": 0.0,
            "total": 0.0, "cur_ddi": 0.0, "avg_ddi": 0.0
        }


        pre = [0.0 for _ in range(self.hist)]
        pre_ddi = [0 for _ in range(self.hist)]

        for step, input in enumerate(data):
            for idx, adm in enumerate(input):
                seq_input = []
                for i in range(idx + 1):
                    if i < idx:
                        seq_input.append(input[i])
                    else:
                        seq_input.append([input[i][0], input[i][1], []])

                loss_bce_target = np.zeros((1, self.voc_size[2]))
                loss_bce_target[:, adm[2]] = 1
                loss_multi_target = np.full((1, self.voc_size[2]), -1)
                for j, item in enumerate(adm[2]):
                    loss_multi_target[0][j] = item

                if self.use_amp and self.scaler is not None:
                    from torch.cuda.amp import autocast
                    with autocast():
                        if self.drug_var:
                            result, loss_ddi, vq_losses = model(seq_input)
                        else:
                            result, loss_ddi, _ = model(seq_input)
                            vq_losses = None
                else:
                    if self.drug_var:
                        result, loss_ddi, vq_losses = model(seq_input)
                    else:
                        result, loss_ddi, _ = model(seq_input)
                        vq_losses = None

                loss_bce = F.binary_cross_entropy_with_logits(
                    result, torch.tensor(loss_bce_target, dtype=torch.float, device=self.device)
                )
                loss_multi = F.multilabel_margin_loss(
                    torch.sigmoid(result), torch.tensor(loss_multi_target, dtype=torch.long, device=self.device)
                )
                sim_reg_loss = 0

                result_np = torch.sigmoid(result).detach().cpu().numpy()[0]
                result_np[result_np >= 0.5] = 1
                result_np[result_np < 0.5] = 0
                y_label = np.where(result_np == 1)[0]
                current_ddi_rate = ddi_rate_score([[y_label]], self.ddi_adj)

                pre.pop(0); pre.append(current_ddi_rate)
                avg_ddi = sum(pre) / len(pre)

                pre_ddi.pop(0); pre_ddi.append(loss_ddi)
                avg_loss_ddi = sum(pre_ddi) / len(pre_ddi)

                ddi_losses_epoch.append(loss_ddi.detach().cpu().item())

                if avg_ddi <= self.target_ddi:
                    if current_ddi_rate <= self.target_ddi:
                        main_loss = 0.95 * loss_bce + 0.05 * loss_multi
                    else:
                        main_loss = (0.99 * (0.95 * loss_bce + 0.05 * loss_multi) + 0.01 * loss_ddi)
                else:
                    beta = self.kp * (1 / (avg_ddi / self.target_ddi - 1 + 1e-8))
                    beta = min(math.tanh(beta), 1)
                    main_loss = (beta * (0.95 * loss_bce + 0.05 * loss_multi) +
                                (1 - beta) * loss_ddi + (1 - beta) * sim_reg_loss)

                total_loss = main_loss
                if self.drug_var and vq_losses is not None:
                    vq_frozen = False
                    vq_replaced = False
                    if hasattr(model, 'graph_network'):
                        if hasattr(model.graph_network, 'msq') and model.graph_network.msq is None:
                            vq_replaced = True
                        elif hasattr(model.graph_network, 'msq') and model.graph_network.msq is not None:
                            vq_frozen = not any(p.requires_grad for p in model.graph_network.msq.parameters())
                    
                    if vq_replaced:
                        total_loss = main_loss
                    elif not vq_frozen:
                        target = self.config.get("VQ_rate", 0.1)
                        warmup = int(self.config.get("VQ_warmup", 0))
                        
                        if warmup > 0:
                            vq_w = target * min(1.0, (epoch + 1) / float(warmup))
                        else:
                            vq_w = target
                        
                        adaptive_weight = self.config.get('VQ_ADAPTIVE_WEIGHT', False)
                        decay_after = self.config.get('VQ_DECAY_AFTER_EPOCHS', -1)
                        freeze_after = self.config.get('VQ_FREEZE_AFTER_EPOCHS', -1)
                        
                        if adaptive_weight and decay_after > 0 and epoch >= decay_after:
                            if isinstance(vq_losses, dict):
                                vq_total_val = vq_losses.get("total", torch.tensor(0.0, device=self.device))
                            else:
                                vq_total_val = vq_losses if isinstance(vq_losses, torch.Tensor) else torch.tensor(0.0, device=self.device)
                            
                            vq_loss_value = float(vq_total_val.item()) if isinstance(vq_total_val, torch.Tensor) else float(vq_total_val)
                            
                            if vq_loss_value < 0.01:
                                if freeze_after > 0 and freeze_after > decay_after:
                                    decay_factor = max(0.0, 1.0 - (epoch - decay_after) / (freeze_after - decay_after))
                                else:
                                    decay_factor = max(0.1, 1.0 - (epoch - decay_after) * 0.1)
                                vq_w = vq_w * decay_factor
                        
                        if freeze_after > 0 and epoch >= freeze_after:
                            vq_w = 0.0
                        
                        if vq_w > 0:
                            if isinstance(vq_losses, dict):
                                vq_total = vq_losses.get("total", torch.tensor(0.0, device=self.device))
                            else:
                                vq_total = vq_losses if isinstance(vq_losses, torch.Tensor) else torch.tensor(0.0, device=self.device)
                            
                            if self.config.get('ENABLE_GRAD_CHECK', True):
                                if torch.isnan(vq_total) or torch.isinf(vq_total):
                                    print(f"Warning: Abnormal VQ loss detected: {vq_total}, setting to 0")
                                    vq_total = torch.tensor(0.0, device=self.device)
                                else:
                                    vq_total = torch.clamp(vq_total, max=100.0)
                            
                            total_loss = main_loss + vq_w * vq_total
                        else:
                            total_loss = main_loss
                    else:
                        total_loss = main_loss
                
                if self.config.get('ENABLE_GRAD_CHECK', True):
                    if torch.isnan(total_loss) or torch.isinf(total_loss):
                        print(f"Warning: Abnormal total loss detected: {total_loss}, skipping this step")
                        optimizer.zero_grad()
                        continue

                optimizer.zero_grad()
                
                if self.use_amp and self.scaler is not None:
                    from torch.cuda.amp import autocast
                    self.scaler.scale(total_loss).backward()
                    
                    grad_clip = self.config.get('GRAD_CLIP', 1.0)
                    if grad_clip > 0:
                        self.scaler.unscale_(optimizer)
                        grad_norm = torch.nn.utils.clip_grad_norm_(
                            parameters=model.parameters(), 
                            max_norm=grad_clip
                        )
                        if self.config.get('ENABLE_GRAD_CHECK', True):
                            if torch.isnan(grad_norm) or torch.isinf(grad_norm):
                                print(f"Warning: Abnormal gradient norm detected: {grad_norm}, skipping this step")
                                optimizer.zero_grad()
                                continue
                    
                    self.scaler.step(optimizer)
                    self.scaler.update()
                else:
                    total_loss.backward()
                    
                    grad_clip = self.config.get('GRAD_CLIP', 1.0)
                    if grad_clip > 0:
                        grad_norm = torch.nn.utils.clip_grad_norm_(
                            parameters=model.parameters(), 
                            max_norm=grad_clip
                        )
                        if self.config.get('ENABLE_GRAD_CHECK', True):
                            if torch.isnan(grad_norm) or torch.isinf(grad_norm):
                                print(f"Warning: Abnormal gradient norm detected: {grad_norm}, skipping this step")
                                optimizer.zero_grad()
                                continue
                    
                    optimizer.step()

                epoch_losses["bce"].append(float(loss_bce.item()))
                epoch_losses["multi"].append(float(loss_multi.item()))
                epoch_losses["ddi"].append(float(loss_ddi.item()))
                epoch_losses["total"].append(float(total_loss.item()))
                epoch_losses["cur_ddi"].append(float(current_ddi_rate))
                epoch_losses["avg_ddi"].append(float(avg_ddi))
                
                if vq_losses is not None:
                    def safe_get_value(key, default=0.0):
                        val = vq_losses.get(key, default)
                        if isinstance(val, torch.Tensor):
                            return float(val.item())
                        return float(val)
                    
                    epoch_losses["vq_recon"].append(safe_get_value("recon"))
                    epoch_losses["vq_codebook"].append(safe_get_value("codebook"))
                    epoch_losses["vq_commit"].append(safe_get_value("commit"))
                    epoch_losses["vq_total"].append(safe_get_value("total"))
                    epoch_losses["vq_usage"].append(safe_get_value("usage_ratio", 0.0))

                last_logs.update({
                    "bce": float(loss_bce.item()),
                    "multi": float(loss_multi.item()),
                    "ddi": float(loss_ddi.item()),
                    "cur_ddi": float(current_ddi_rate),
                    "avg_ddi": float(avg_ddi),
                    "total": float(total_loss.item())
                })
                if vq_losses is not None:
                    def safe_get_value(key, default=0.0):
                        val = vq_losses.get(key, default)
                        if isinstance(val, torch.Tensor):
                            return float(val.item())
                        return float(val)
                    
                    last_logs["vq_recon"] = safe_get_value("recon")
                    last_logs["vq_codebook"] = safe_get_value("codebook")
                    last_logs["vq_commit"] = safe_get_value("commit")
                    last_logs["vq_total"] = safe_get_value("total")
                    last_logs["vq_usage"] = safe_get_value("usage_ratio", 0.0)


            now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            if step % self.log_interval == 0:
                if self.drug_var:
                    llprint(
                        f"\r[{now}] step {step}/{len(data)} | "
                        f"BCE {last_logs['bce']:.4f} | MLT {last_logs['multi']:.4f} | DDI {last_logs['ddi']:.4f} | "
                        f"VQ(R:{last_logs['vq_recon']:.4f},C:{last_logs['vq_codebook']:.4f},M:{last_logs['vq_commit']:.4f},T:{last_logs['vq_total']:.4f},U:{last_logs['vq_usage']:.2%}) | "
                        f"TOTAL {last_logs['total']:.4f} | DDI(cur:{last_logs['cur_ddi']:.4f}, avg:{last_logs['avg_ddi']:.4f})"
                    )
                else:
                    llprint(
                        f"\r[{now}] step {step}/{len(data)} | "
                        f"BCE {last_logs['bce']:.4f} | MLT {last_logs['multi']:.4f} | DDI {last_logs['ddi']:.4f} | "
                        f"TOTAL {last_logs['total']:.4f} | DDI(cur:{last_logs['cur_ddi']:.4f}, avg:{last_logs['avg_ddi']:.4f})"
                    )
            
        print()
        
        avg_metrics = {
            "ddi_mean": sum(ddi_losses_epoch) / len(ddi_losses_epoch) if ddi_losses_epoch else 0.0,
            "bce": np.mean(epoch_losses["bce"]) if epoch_losses["bce"] else 0.0,
            "multi": np.mean(epoch_losses["multi"]) if epoch_losses["multi"] else 0.0,
            "ddi": np.mean(epoch_losses["ddi"]) if epoch_losses["ddi"] else 0.0,
            "total": np.mean(epoch_losses["total"]) if epoch_losses["total"] else 0.0,
            "cur_ddi": np.mean(epoch_losses["cur_ddi"]) if epoch_losses["cur_ddi"] else 0.0,
            "avg_ddi": np.mean(epoch_losses["avg_ddi"]) if epoch_losses["avg_ddi"] else 0.0,
        }
        
        if self.drug_var and epoch_losses["vq_recon"]:
            avg_metrics.update({
                "vq_recon": np.mean(epoch_losses["vq_recon"]),
                "vq_codebook": np.mean(epoch_losses["vq_codebook"]),
                "vq_commit": np.mean(epoch_losses["vq_commit"]),
                "vq_total": np.mean(epoch_losses["vq_total"]),
                "vq_usage": np.mean(epoch_losses["vq_usage"]),
            })
        
        if optimizer_updated:
            return avg_metrics, optimizer
        return avg_metrics



    def eval(self, model, data):
        print('Evaluating:')
        model.eval()
        
        smm_record = []
        ja, prauc, avg_p, avg_r, avg_f1 = [[] for _ in range(5)]
        med_cnt, visit_cnt = 0, 0

        for step, input in enumerate(data):
            y_gt, y_pred, y_pred_prob, y_pred_label = [], [], [], []
            for adm_idx, adm in enumerate(input):
                seq_input = []
                for i in range(adm_idx + 1):
                    if i < adm_idx:
                        seq_input.append(input[i])
                    else:
                        seq_input.append([input[i][0], input[i][1], []])
                
                target_output, _, _ = model(seq_input)
                y_gt_tmp = np.zeros(self.voc_size[2])
                y_gt_tmp[adm[2]] = 1
                y_gt.append(y_gt_tmp) # binary label

                # prediction prod
                target_output = torch.sigmoid(target_output).detach().cpu().numpy()[0]
                y_pred_prob.append(target_output)

                # prediction med set
                y_pred_tmp = target_output.copy()
                y_pred_tmp[y_pred_tmp >= 0.5] = 1
                y_pred_tmp[y_pred_tmp < 0.5] = 0
                y_pred.append(y_pred_tmp)

                # prediction label
                y_pred_label_tmp = np.where(y_pred_tmp == 1)[0]
                y_pred_label.append(sorted(y_pred_label_tmp))

                visit_cnt += 1 
                med_cnt += len(y_pred_label_tmp)
            smm_record.append(y_pred_label)

            adm_ja, adm_prauc, adm_avg_p, adm_avg_r, adm_avg_f1 = calculate_metrics(
                np.array(y_gt), np.array(y_pred), np.array(y_pred_prob)
            )
            ja.append(adm_ja)
            prauc.append(adm_prauc)
            avg_p.append(adm_avg_p)
            avg_r.append(adm_avg_r)
            avg_f1.append(adm_avg_f1)
            # llprint("\rtest step: {} / {}".format(step, len(data)))

        # ddi rate
        ddi_rate = ddi_rate_score(smm_record, self.ddi_adj)

        llprint(
            "\nDDI Rate: {:.4}, Jaccard: {:.4},  PRAUC: {:.4}, AVG_PRC: {:.4}, AVG_RECALL: {:.4}, AVG_F1: {:.4}, AVG_MED: {:.4}\n".format(
                ddi_rate,
                np.mean(ja),
                np.mean(prauc),
                np.mean(avg_p),
                np.mean(avg_r),
                np.mean(avg_f1),
                med_cnt / visit_cnt,
            )
        )

        return (
            ddi_rate,
            np.mean(ja),
            np.mean(prauc),
            np.mean(avg_p),
            np.mean(avg_r),
            np.mean(avg_f1),
            med_cnt / visit_cnt,
        )


    def main(self, test=False, case=False):
        model = self.get_model()
        
        optimizer, warmup_scheduler, scheduler = self.get_opt(model)
        
        criterion = None 
        history = defaultdict(list)
        best_epoch, best_ja = 0, 0
        
        ddi_losses, ddi_values = [],[]

        for epoch in range(self.epochs):
            epoch_start = time.time()
            print(f"\n{'='*80}")
            print(f"Epoch {epoch}/{self.epochs}")
            print(f"{'='*80}")
            
            train_result = self.train(model, self.data_train, criterion, optimizer, epoch)
            if isinstance(train_result, tuple):
                train_metrics, optimizer = train_result
            else:
                train_metrics = train_result
            ddi_mean = train_metrics["ddi_mean"]
            ddi_losses.append(ddi_mean)
            
            ddi_rate, ja, prauc, avg_p, avg_r, avg_f1, avg_med = self.eval(
                model, self.data_test)
            
            ddi_values.append(ddi_rate)

            warmup_scheduler.step()
            scheduler.step()
            
            current_lr = optimizer.param_groups[0]['lr']
            if epoch % 5 == 0 or epoch == 0:
                print(f"Epoch {epoch}: Learning rate = {current_lr:.2e}")
                
            history["ja"].append(ja)
            history["ddi_rate"].append(ddi_rate)
            history["avg_p"].append(avg_p)
            history["avg_r"].append(avg_r)
            history["avg_f1"].append(avg_f1)
            history["prauc"].append(prauc)
            history["med"].append(avg_med)

            
            if self.use_wandb:
                log_dict = {
                    "epoch": epoch,
                    "eval/ddi_rate": ddi_rate,
                    "eval/jaccard": ja,
                    "eval/prauc": prauc,
                    "eval/avg_precision": avg_p,
                    "eval/avg_recall": avg_r,
                    "eval/avg_f1": avg_f1,
                    "eval/avg_med": avg_med,
                    "train/ddi_loss_mean": ddi_mean,
                    "train/bce_loss": train_metrics["bce"],
                    "train/multi_loss": train_metrics["multi"],
                    "train/ddi_loss": train_metrics["ddi"],
                    "train/total_loss": train_metrics["total"],
                    "train/current_ddi_rate": train_metrics["cur_ddi"],
                    "train/avg_ddi_rate": train_metrics["avg_ddi"],
                    "learning_rate": current_lr,
                }
                
                if self.drug_var and "vq_recon" in train_metrics:
                    log_dict.update({
                        "train/vq_recon": train_metrics["vq_recon"],
                        "train/vq_codebook": train_metrics["vq_codebook"],
                        "train/vq_commit": train_metrics["vq_commit"],
                        "train/vq_total": train_metrics["vq_total"],
                        "train/vq_usage_ratio": train_metrics["vq_usage"],
                    })
                
                wandb.log(log_dict)
                
                if epoch != 0 and best_ja < ja:
                    wandb.run.summary["best_epoch"] = epoch
                    wandb.run.summary["best_jaccard"] = ja
                    wandb.run.summary["best_ddi_rate"] = ddi_rate
                    wandb.run.summary["best_prauc"] = prauc
                    wandb.run.summary["best_f1"] = avg_f1
                    wandb.run.summary["best_avg_med"] = avg_med


            save_dir = os.path.join(self.log, self.model_name + '-' + self.task)
            if not os.path.exists(save_dir):
                os.makedirs(save_dir)
                
            torch.save(
                model.state_dict(),
                open(os.path.join(self.log, self.model_name + '-' + self.task,
                        "Epoch_{}_TARGET_{:.2}_JA_{:.4}_DDI_{:.4}.model".format(
                            epoch, self.target_ddi, ja, ddi_rate),),"wb",),)

            if epoch != 0 and best_ja < ja:
                best_epoch = epoch
                best_ja = ja

            print("best_epoch: {}".format(best_epoch))
            
        with open(os.path.join(
                self.log,
                    self.model_name + '-' + self.task, "ddi_loss_{}.txt".format(self.model_name)
            ), 'w') as Fout:
            for dloss, dvalue in zip(ddi_losses, ddi_values):
                Fout.write(f'{dloss}\t{dvalue}\n')            
            
        dill.dump(
            history,
            open(
                os.path.join(
                    self.log, self.model_name + '-' + self.task, "history2_{}.pkl".format(self.model_name)
                ),
                "wb",
            ),
        )
