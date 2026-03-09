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
from utils import train_test_split, calculate_metrics, ddi_rate_score, llprint, Timer, topk_precision, topk_acc, compute_disease_frequency, generate_rare_disease_mask, build_diag_cooccurrence_graph
from model.models import DiseasePred

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    wandb = None

class DiseaseTrainer():
    def __init__(self, config, device, datasets):
        super(DiseaseTrainer, self).__init__()
        self.use_cuda = config["USE_CUDA"]
        self.device = device
        self.data, self.voc = datasets
        
        self.diag_adj = None
        self.rare_disease_mask = None
        self.cooccur_graph = None
        
        need_rare_info = config.get('USE_CONDITIONAL_VQ', False) or config.get('USE_RARE_BCE', False)
        need_graph = config.get('USE_GRAPH_ENHANCE', False) or config.get('USE_COOCCUR_CLASSIFIER', False)
        if config.get('USE_DIAG_VQ', False) or need_rare_info or need_graph:
            print("正在计算诊断相关数据（频率、共现图）...")
            diag_voc = self.voc['diag_voc']
            diag_voc_size = len(diag_voc.idx2word)
            
            if need_rare_info:
                disease_freq = compute_disease_frequency(self.data, diag_voc)
                rare_threshold = config.get('diag_vq', {}).get('rare_threshold', 0.8)
                self.rare_disease_mask = generate_rare_disease_mask(
                    disease_freq, diag_voc_size, rare_threshold, device=self.device
                )
                rare_count = self.rare_disease_mask.sum().item()
                print(f"  罕见疾病数量: {rare_count}/{diag_voc_size} (阈值: {rare_threshold})")
            
            if need_graph:
                min_cooccur = config.get('diag_vq', {}).get('min_cooccur', 2)
                self.diag_adj = build_diag_cooccurrence_graph(
                    self.data, diag_voc_size, min_cooccur
                )
                print(f"  诊断共现图构建完成，非零边数: {(self.diag_adj > 0).sum()}")
                
                if config.get('USE_COOCCUR_CLASSIFIER', False):
                    from utils import build_cooccur_graph_for_geometric
                    self.cooccur_graph = build_cooccur_graph_for_geometric(
                        self.diag_adj, device=self.device
                    )
                    if self.cooccur_graph is not None:
                        if hasattr(self.cooccur_graph, 'edge_index'):
                            edge_count = self.cooccur_graph.edge_index.size(1)
                        elif isinstance(self.cooccur_graph, dict):
                            edge_count = self.cooccur_graph['edge_index'].size(1)
                        else:
                            edge_count = 0
                        print(f"  共现图（torch_geometric格式）构建完成，边数: {edge_count}")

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

        self.model_name = config.get("MODEL", "DiseasePred")
        self.log = config['LOG']
        self.hist = config.get('HIST', 3)

        self.ehr_atte = config.get('EHR_ATTE', True)
        self.ehr_atte_para = (config.get('EHR_patch_encoder', 'attn'), config.get('EHR_inter_model', 'transformer'))

        self.config = config

        self.use_wandb = WANDB_AVAILABLE and wandb.run is not None
        if self.use_wandb:
            print("✅ Wandb已启用，将记录训练指标")

        self.result = {}

        self.get_data()

    def get_data(self):
        self.diag_voc, self.pro_voc, self.med_voc = self.voc["diag_voc"], self.voc["pro_voc"], self.voc["med_voc"]
        self.voc_size = (len(self.diag_voc.idx2word), len(self.pro_voc.idx2word), len(self.med_voc.idx2word))
        print(f"词汇表大小 - 诊断: {self.voc_size[0]}, 手术: {self.voc_size[1]}, 药物: {self.voc_size[2]}")

        # train-test split
        split_point = int(len(self.data) * self.ratio)
        self.data_train, self.data_valid, self.data_test = train_test_split(self.data, split_point)



    def get_model(self):
        ehr_atte = self.config.get('EHR_ATTE', True)
        ehr_para = (self.config.get('EHR_patch_encoder', 'attn'), self.config.get('EHR_inter_model', 'transformer'))
        
        model = DiseasePred(
            vocab_size=self.voc_size, 
            emb_dim=self.embed_dim, 
            diag_adj=self.diag_adj,
            device=self.device, 
            modules=(ehr_atte, ehr_para), 
            config=self.config,
            rare_disease_mask=self.rare_disease_mask,
            cooccur_graph=self.cooccur_graph
        )
        model = model.to(self.device)
        
        if self.use_wandb:
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            wandb.config.update({
                "model/total_parameters": total_params,
                "model/trainable_parameters": trainable_params,
            })
            
            model_config = {
                "ehr_atte": self.ehr_atte,
                "ehr_patch_encoder": self.ehr_atte_para[0] if self.ehr_atte else None,
                "ehr_inter_model": self.ehr_atte_para[1] if self.ehr_atte else None,
                "use_fastformer": self.config.get('FASEFORMER', False),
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

        epoch_losses = {
            "bce": [],
            "multi": [],
            "total": [],
        }
        
        last_logs = {
            "bce": 0.0, "multi": 0.0,
            "total": 0.0
        }

        for step, input in enumerate(data):
            for idx, adm in enumerate(input):
                if idx + 1 >= len(input):
                    continue
                
                seq_input = input[: idx+1]
                next_adm = input[idx + 1]

                loss_bce_target = np.zeros((1, self.voc_size[0]))
                loss_bce_target[:, next_adm[0]] = 1
                loss_multi_target = np.full((1, self.voc_size[0]), -1)
                for j, item in enumerate(next_adm[0]):
                    if j < self.voc_size[0]:
                        loss_multi_target[0][j] = item

                result, loss_ddi, vq_losses = model(seq_input)

                y_target = torch.FloatTensor(loss_bce_target).to(self.device)
                logits = result
                
                if self.config.get('USE_LABEL_SMOOTHING', False):
                    smoothing = float(self.config.get('LABEL_SMOOTHING', 0.1))
                    num_classes = y_target.size(1)
                    y_target_smooth = y_target * (1 - smoothing) + smoothing / num_classes
                else:
                    y_target_smooth = y_target
                
                if self.config.get('USE_RARE_BCE', False) and self.rare_disease_mask is not None:
                    weight = torch.ones_like(y_target_smooth)
                    rare_weight = float(self.config.get('RARE_BCE_WEIGHT', 2.0))
                    rare_mask = self.rare_disease_mask.to(self.device)
                    weight[:, rare_mask] = rare_weight
                    loss_bce = F.binary_cross_entropy_with_logits(
                        logits, y_target_smooth, weight=weight
                    )
                else:
                    loss_bce = F.binary_cross_entropy_with_logits(
                        logits, y_target_smooth
                    )
                loss_multi = F.multilabel_margin_loss(
                    torch.sigmoid(result), torch.LongTensor(loss_multi_target).to(self.device)
                )

                main_loss = 0.95 * loss_bce + 0.05 * loss_multi
                
                vq_weight = 0.0
                use_adaptive_vq_weight = False
                if self.config.get('USE_DIAG_VQ', False):
                    diag_vq_config = self.config.get('diag_vq', {})
                    vq_weight = diag_vq_config.get('vq_rate', 0.1) if isinstance(diag_vq_config, dict) else 0.1
                    use_adaptive_vq_weight = diag_vq_config.get('use_adaptive_vq_weight', False)
                    
                    if use_adaptive_vq_weight:
                        adaptive_factor = diag_vq_config.get('adaptive_factor', 0.5)
                        if not hasattr(self, 'vq_weight_schedule'):
                            self.vq_weight_schedule = []
                        early_epochs = int(self.epochs * 0.3)
                        if epoch < early_epochs:
                            adaptive_mult = 0.1 + (adaptive_factor - 0.1) * (epoch / early_epochs)
                        else:
                            late_progress = (epoch - early_epochs) / max(self.epochs - early_epochs, 1)
                            adaptive_mult = adaptive_factor + (1.0 - adaptive_factor) * late_progress
                        vq_weight = vq_weight * adaptive_mult
                        self.vq_weight_schedule.append(adaptive_mult)
                
                if vq_losses is not None and vq_weight > 0:
                    if isinstance(vq_losses, dict):
                        vq_loss = vq_losses.get("total", torch.tensor(0.0, device=self.device))
                        if use_adaptive_vq_weight and 'recon' in vq_losses and 'codebook' in vq_losses:
                            recon_weight = diag_vq_config.get('recon_weight', 1.0)
                            codebook_weight = diag_vq_config.get('codebook_weight', 1.0)
                            commit_weight = diag_vq_config.get('commit_weight', 1.0)
                            
                            weighted_vq_loss = (
                                recon_weight * vq_losses.get("recon", torch.tensor(0.0, device=self.device)) +
                                codebook_weight * vq_losses.get("codebook", torch.tensor(0.0, device=self.device)) +
                                commit_weight * vq_losses.get("commit", torch.tensor(0.0, device=self.device))
                            )
                            vq_loss = weighted_vq_loss
                    else:
                        vq_loss = vq_losses if isinstance(vq_losses, torch.Tensor) else torch.tensor(0.0, device=self.device)
                    total_loss = main_loss + vq_weight * vq_loss
                else:
                    total_loss = main_loss
                
                if self.config.get('USE_RARE_OVERSAMPLE', False) and self.rare_disease_mask is not None:
                    rare_mask_np = self.rare_disease_mask.cpu().numpy()
                    has_rare = any(
                        (code < len(rare_mask_np) and rare_mask_np[code])
                        for code in next_adm[0]
                    )
                    if has_rare:
                        mult = int(self.config.get('RARE_OVERSAMPLE_MULT', 2))
                        mult = max(1, mult)
                        total_loss = total_loss * mult

                if self.config.get('ENABLE_GRAD_CHECK', True):
                    if torch.isnan(total_loss) or torch.isinf(total_loss):
                        print(f"Warning: Abnormal total loss detected: {total_loss}, skipping this step")
                        optimizer.zero_grad()
                        continue

                optimizer.zero_grad()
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
                epoch_losses["total"].append(float(total_loss.item()))

                last_logs.update({
                    "bce": float(loss_bce.item()),
                    "multi": float(loss_multi.item()),
                    "total": float(total_loss.item())
                })

            now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            if step % self.log_interval == 0:
                llprint(
                    f"\r[{now}] step {step}/{len(data)} | "
                    f"BCE {last_logs['bce']:.4f} | MLT {last_logs['multi']:.4f} | "
                    f"TOTAL {last_logs['total']:.4f}"
                )
            
        print()
        
        avg_metrics = {
            "bce": np.mean(epoch_losses["bce"]) if epoch_losses["bce"] else 0.0,
            "multi": np.mean(epoch_losses["multi"]) if epoch_losses["multi"] else 0.0,
            "total": np.mean(epoch_losses["total"]) if epoch_losses["total"] else 0.0,
        }
        
        return avg_metrics



    def eval(self, model, data):
        print('Evaluating:')
        model.eval()
        
        ja, prauc, avg_p, avg_r, avg_f1, auroc = [[] for _ in range(6)]
        diag_cnt, visit_cnt = 0, 0
        
        all_y_gt = []
        all_y_pred_prob = []

        for step, input in enumerate(data):
            y_gt, y_pred, y_pred_prob, y_pred_label = [], [], [], []
            for adm_idx, adm in enumerate(input):
                if adm_idx + 1 >= len(input):
                    continue
                
                next_adm = input[adm_idx + 1]
                target_output, _, _ = model(input[: adm_idx + 1])
                
                y_gt_tmp = np.zeros(self.voc_size[0])
                y_gt_tmp[next_adm[0]] = 1
                y_gt.append(y_gt_tmp) # binary label

                # prediction prob
                target_output = torch.sigmoid(target_output).detach().cpu().numpy()[0]
                y_pred_prob.append(target_output)

                # prediction diag set
                y_pred_tmp = target_output.copy()
                y_pred_tmp[y_pred_tmp >= 0.5] = 1
                y_pred_tmp[y_pred_tmp < 0.5] = 0
                y_pred.append(y_pred_tmp)

                # prediction label
                y_pred_label_tmp = np.where(y_pred_tmp == 1)[0]
                y_pred_label.append(sorted(y_pred_label_tmp))

                visit_cnt += 1 
                diag_cnt += len(y_pred_label_tmp)
            
            if len(y_gt) > 0:
                adm_ja, adm_prauc, adm_avg_p, adm_avg_r, adm_avg_f1, adm_auroc = calculate_metrics(
                    np.array(y_gt), np.array(y_pred), np.array(y_pred_prob)
                )
                ja.append(adm_ja)
                prauc.append(adm_prauc)
                avg_p.append(adm_avg_p)
                avg_r.append(adm_avg_r)
                avg_f1.append(adm_avg_f1)
                auroc.append(adm_auroc)
                
                all_y_gt.extend(y_gt)
                all_y_pred_prob.extend(y_pred_prob)
        
        all_y_gt_arr = np.array(all_y_gt) if len(all_y_gt) > 0 else None
        all_y_prob_arr = np.array(all_y_pred_prob) if len(all_y_pred_prob) > 0 else None

        topk_main = self.config.get('TOPK', 20)
        k_list = [10, 20]
        topk_results = {}
        if all_y_gt_arr is not None and all_y_prob_arr is not None:
            for k in k_list:
                topk_results[k] = {
                    "prec": topk_precision(all_y_gt_arr, all_y_prob_arr, k=k),
                    "acc": topk_acc(all_y_gt_arr, all_y_prob_arr, k=k),
                }
        else:
            for k in k_list:
                topk_results[k] = {"prec": 0.0, "acc": 0.0}

        topk_prec = topk_results.get(topk_main, topk_results[20])["prec"]
        topk_acc_val = topk_results.get(topk_main, topk_results[20])["acc"]

        rare_metrics = None
        if self.rare_disease_mask is not None and all_y_gt_arr is not None:
            rare_idx = np.where(self.rare_disease_mask.cpu().numpy())[0]
            if len(rare_idx) > 0:
                y_gt_rare = all_y_gt_arr[:, rare_idx]
                y_prob_rare = all_y_prob_arr[:, rare_idx]
                rare_ja, rare_prauc, _, _, _, rare_auroc = calculate_metrics(
                    y_gt_rare, (y_prob_rare >= 0.5).astype(int), y_prob_rare
                )
                rare_topk = {
                    k: {
                        "prec": topk_precision(y_gt_rare, y_prob_rare, k=min(k, y_gt_rare.shape[1])),
                        "acc": topk_acc(y_gt_rare, y_prob_rare, k=min(k, y_gt_rare.shape[1])),
                    }
                    for k in k_list
                }
                rare_metrics = {
                    "ja": rare_ja,
                    "auprc": rare_prauc,
                    "auroc": rare_auroc,
                    "topk": rare_topk,
                }

        auprc = np.mean(prauc) if prauc else 0  # AUPRC
        auroc_mean = np.mean(auroc) if auroc else 0  # AUROC
        
        llprint(
            "\nJaccard: {:.4},  AUPRC: {:.4}, AUROC: {:.4}, AVG_PRC: {:.4}, AVG_RECALL: {:.4}, AVG_F1: {:.4}, AVG_DIAG: {:.4}\n".format(
                np.mean(ja) if ja else 0,
                auprc,
                auroc_mean,
                np.mean(avg_p) if avg_p else 0,
                np.mean(avg_r) if avg_r else 0,
                np.mean(avg_f1) if avg_f1 else 0,
                diag_cnt / visit_cnt if visit_cnt > 0 else 0,
            )
        )
        for k in k_list:
            llprint(
                "Top-{}  Pres@{}: {:.4}, Acc@{}: {:.4}\n".format(
                    k, k, topk_results[k]["prec"], k, topk_results[k]["acc"]
                )
            )
        if rare_metrics is not None:
            llprint(
                "Rare-only  Jaccard: {:.4f}, AUPRC: {:.4f}, AUROC: {:.4f}\n".format(
                    float(rare_metrics["ja"]),
                    float(rare_metrics["auprc"]),
                    float(rare_metrics["auroc"]),
                )
            )
            for k in k_list:
                llprint(
                    "Rare-only Top-{}  Pres@{}: {:.4f}, Acc@{}: {:.4f}\n".format(
                        k,
                        k,
                        float(rare_metrics["topk"][k]["prec"]),
                        k,
                        float(rare_metrics["topk"][k]["acc"]),
                    )
                )

        return (
            0.0,  # dummy ddi_rate
            np.mean(ja) if ja else 0,
            auprc,  # AUPRC
            auroc_mean,  # AUROC
            np.mean(avg_p) if avg_p else 0,
            np.mean(avg_r) if avg_r else 0,
            np.mean(avg_f1) if avg_f1 else 0,
            diag_cnt / visit_cnt if visit_cnt > 0 else 0,
            topk_prec,  # Pres@K
            topk_acc_val,  # Acc@K
        )


    def main(self, test=False, case=False):
        model = self.get_model()
        
        optimizer, warmup_scheduler, scheduler = self.get_opt(model)
        
        criterion = None 
        history = defaultdict(list)
        best_epoch, best_acc20 = 0, 0
        
        top5_checkpoints = []
        
        ddi_losses, ddi_values = [],[]

        for epoch in range(self.epochs):
            epoch_start = time.time()
            print(f"\n{'='*80}")
            print(f"Epoch {epoch}/{self.epochs}")
            print(f"{'='*80}")
            
            if hasattr(model, 'diag_msq') and model.diag_msq is not None:
                model.diag_msq.update_beta(epoch=epoch)
            if hasattr(model, 'conditional_diag_msq') and model.conditional_diag_msq is not None:
                model.conditional_diag_msq.update_beta(epoch=epoch)
            
            train_metrics = self.train(model, self.data_train, criterion, optimizer, epoch)
            
            ddi_rate, ja, auprc, auroc, avg_p, avg_r, avg_f1, avg_diag, topk_prec, topk_acc = self.eval(
                model, self.data_test)

            warmup_scheduler.step()
            scheduler.step()
            
            current_lr = optimizer.param_groups[0]['lr']
            if epoch % 5 == 0 or epoch == 0:
                print(f"Epoch {epoch}: Learning rate = {current_lr:.2e}")
                
            history["ja"].append(ja)
            history["avg_p"].append(avg_p)
            history["avg_r"].append(avg_r)
            history["avg_f1"].append(avg_f1)
            history["auprc"].append(auprc)
            history["auroc"].append(auroc)
            history["diag"].append(avg_diag)
            history["topk_prec"].append(topk_prec)
            history["topk_acc"].append(topk_acc)

            
            if self.use_wandb:
                log_dict = {
                    "epoch": epoch,
                    "eval/jaccard": ja,
                    "eval/auprc": auprc,
                    "eval/auroc": auroc,
                    "eval/avg_precision": avg_p,
                    "eval/avg_recall": avg_r,
                    "eval/avg_f1": avg_f1,
                    "eval/avg_diag": avg_diag,
                    "eval/topk_precision": topk_prec,
                    "eval/topk_accuracy": topk_acc,
                    "train/bce_loss": train_metrics["bce"],
                    "train/multi_loss": train_metrics["multi"],
                    "train/total_loss": train_metrics["total"],
                    "learning_rate": current_lr,
                }
                wandb.log(log_dict)
                
                if best_acc20 < topk_acc:
                    wandb.run.summary["best_epoch"] = epoch
                    wandb.run.summary["best_jaccard"] = ja
                    wandb.run.summary["best_auprc"] = auprc
                    wandb.run.summary["best_auroc"] = auroc
                    wandb.run.summary["best_f1"] = avg_f1
                    wandb.run.summary["best_topk_precision"] = topk_prec
                    wandb.run.summary["best_topk_accuracy"] = topk_acc

            save_dir = os.path.join(self.log, self.model_name + '-' + self.task)
            if not os.path.exists(save_dir):
                os.makedirs(save_dir)
            
            checkpoint_filename = "Epoch_{}_Acc20_{:.4}_JA_{:.4}.model".format(
                epoch, topk_acc, ja
            )
            checkpoint_path = os.path.join(save_dir, checkpoint_filename)
            
            torch.save(
                model.state_dict(),
                open(checkpoint_path, "wb"),
            )
            
            if best_acc20 < topk_acc:
                best_epoch = epoch
                best_acc20 = topk_acc
            
            top5_checkpoints.append((epoch, topk_acc, checkpoint_path))
            top5_checkpoints.sort(key=lambda x: x[1], reverse=True)
            if len(top5_checkpoints) > 5:
                for old_epoch, old_acc20, old_path in top5_checkpoints[5:]:
                    if os.path.exists(old_path):
                        try:
                            os.remove(old_path)
                            print(f"删除旧checkpoint: Epoch {old_epoch}, Acc@20: {old_acc20:.4f}")
                        except Exception as e:
                            print(f"删除checkpoint失败 {old_path}: {e}")
                top5_checkpoints = top5_checkpoints[:5]
            
            print("best_epoch: {} (Acc@20: {:.4f})".format(best_epoch, best_acc20))
            
            
        dill.dump(
            history,
            open(
                os.path.join(
                    self.log, self.model_name + '-' + self.task, "history2_{}.pkl".format(self.model_name)
                ),
                "wb",
            ),
        )
