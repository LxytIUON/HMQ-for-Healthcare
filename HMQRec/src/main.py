#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import shutil
import torch
from pathlib import Path
from omegaconf import DictConfig, OmegaConf
import hydra

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    wandb = None

try:
    import git
    GIT_AVAILABLE = True
except ImportError:
    GIT_AVAILABLE = False
    git = None

from utils import seed_everything, dill_load
from trainer import DrugTrainer


def get_git_info():
    """(Documentation)"""
    if not GIT_AVAILABLE:
        return {
            "commit_hash": "unknown",
            "branch": "unknown",
            "is_dirty": False,
            "untracked_files": False,
        }
    
    try:
        repo = git.Repo(search_parent_directories=True)
        return {
            "commit_hash": repo.head.object.hexsha[:8],
            "branch": repo.active_branch.name,
            "is_dirty": repo.is_dirty(),
            "untracked_files": len(repo.untracked_files) > 0,
        }
    except Exception as e:
        print(f"⚠️  无法获取git信息: {e}")
        return {
            "commit_hash": "unknown",
            "branch": "unknown",
            "is_dirty": False,
            "untracked_files": False,
        }


def save_code_snapshot(output_dir, src_dir):
    """(Documentation)"""
    code_snapshot_dir = os.path.join(output_dir, "code_snapshot")
    os.makedirs(code_snapshot_dir, exist_ok=True)
    
    src_path = Path(src_dir)
    copied_files = []
    
    output_dir_abs = Path(output_dir).resolve()
    src_path_abs = src_path.resolve()
    
    file_patterns = ["*.py", "*.yaml", "*.yml"]
    
    for pattern in file_patterns:
        for file_path in src_path.rglob(pattern):
            file_abs = file_path.resolve()
            file_str = str(file_path)
            
            if "__pycache__" in file_str:
                continue
            
            try:
                if output_dir_abs in file_abs.parents:
                    continue
            except:
                pass
            
            try:
                rel_path_str = str(file_abs.relative_to(src_path_abs))
                if "outputs" in rel_path_str.split(os.sep):
                    continue
            except ValueError:
                continue
            
            rel_path = file_path.relative_to(src_path)
            dest_path = Path(code_snapshot_dir) / rel_path
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(file_path, dest_path)
            copied_files.append(str(rel_path))
    
    print(f"✅ 代码快照已保存到: {code_snapshot_dir}")
    print(f"   共保存 {len(copied_files)} 个文件")
    
    if len(copied_files) > 0:
        print("   保存的文件:")
        for f in copied_files[:10]:
            print(f"     - {f}")
        if len(copied_files) > 10:
            print(f"     ... 还有 {len(copied_files) - 10} 个文件")
    
    return code_snapshot_dir


def convert_config_to_dict(cfg: DictConfig) -> dict:
    """(Documentation)"""
    flat_config = {}
    
    flat_config['MODEL'] = cfg.model.name
    flat_config['TASK'] = cfg.project.task
    flat_config['ROOT'] = cfg.paths.root
    flat_config['LOG'] = cfg.paths.log_dir
    flat_config['RATIO'] = cfg.data.ratio
    
    flat_config['SEED'] = cfg.training.seed
    flat_config['USE_CUDA'] = cfg.training.use_cuda
    flat_config['GPU'] = str(cfg.training.gpu)
    flat_config['EPOCH'] = cfg.training.epochs
    flat_config['DIM'] = cfg.model.embed_dim
    flat_config['LR'] = cfg.training.lr
    flat_config['BATCH'] = cfg.training.batch_size
    flat_config['WD'] = cfg.training.weight_decay
    flat_config['DDI'] = cfg.training.ddi_target
    flat_config['KP'] = cfg.training.kp
    flat_config['HIST'] = cfg.training.hist
    flat_config['GRAD_CLIP'] = cfg.training.grad_clip
    flat_config['ENABLE_GRAD_CHECK'] = cfg.training.enable_grad_check
    flat_config['USE_AMP'] = cfg.training.get('use_amp', False)
    flat_config['USE_TORCH_COMPILE'] = cfg.training.get('use_torch_compile', False)
    
    flat_config['EHR_ATTE'] = cfg.model.ehr.use_attention
    flat_config['EHR_patch_encoder'] = cfg.model.ehr.patch_encoder
    flat_config['EHR_inter_model'] = cfg.model.ehr.inter_model
    if hasattr(cfg.model.ehr, 'patch_encoder_params'):
        flat_config['patch_encoder_params'] = OmegaConf.to_container(cfg.model.ehr.patch_encoder_params, resolve=True)
    else:
        flat_config['patch_encoder_params'] = {}
    
    flat_config['DRUG_VAR'] = cfg.model.vq.enabled
    flat_config['VQ_patch'] = tuple(cfg.model.vq.patch)
    flat_config['VQ_Cq'] = cfg.model.vq.Cq
    flat_config['VQ_Vq'] = cfg.model.vq.Vq
    flat_config['VQ_znorm'] = cfg.model.vq.znorm
    flat_config['VQ_beta'] = cfg.model.vq.beta
    flat_config['VQ_rate'] = cfg.model.vq.rate
    flat_config['VQ_warmup'] = cfg.model.vq.warmup
    flat_config['VQ_FREEZE_AFTER_EPOCHS'] = cfg.model.vq.get('freeze_after_epochs', -1)
    flat_config['VQ_REPLACE_WITH_SIMPLE_AFTER_EPOCHS'] = cfg.model.vq.get('replace_with_simple_after_epochs', -1)
    flat_config['USE_SIMPLE_DRUG_ENCODER'] = cfg.model.vq.get('use_simple_encoder', False)
    flat_config['VQ_DECAY_AFTER_EPOCHS'] = cfg.model.vq.get('decay_after_epochs', -1)
    flat_config['VQ_ADAPTIVE_WEIGHT'] = cfg.model.vq.get('adaptive_weight', False)
    
    flat_config['USE_HISTORY_QUERY'] = cfg.model.memory.use_history_query
    
    flat_config['FASEFORMER'] = cfg.model.sequence.use_fastformer
    
    flat_config['USE_1D_VQ'] = cfg.model.use_1d_vq
    flat_config['VQ_1D_num_scales'] = cfg.model.vq_1d_num_scales
    flat_config['VQ_1D_dropout'] = cfg.model.vq_1d_dropout
    flat_config['VQ_1D_use_layer_norm'] = cfg.model.vq_1d_use_layer_norm
    flat_config['VQ_1D_residual_scale'] = cfg.model.vq_1d_residual_scale
    
    task_name = cfg.project.task
    if flat_config['EHR_ATTE']:
        task_name += f"_ERH_{flat_config['EHR_patch_encoder']}_{flat_config['EHR_inter_model']}"
    if flat_config['DRUG_VAR']:
        task_name += "_VQ"
    if flat_config['FASEFORMER']:
        task_name += "_FF"
    task_name += f"_{flat_config['LR']}"
    flat_config['TASK'] = task_name
    
    if WANDB_AVAILABLE and cfg.wandb.enabled:
        flat_config['wandb'] = OmegaConf.to_container(cfg.wandb, resolve=True)
    
    return flat_config


@hydra.main(version_base=None, config_path=".", config_name="config")
def main(cfg: DictConfig):
    """(Documentation)"""
    
    if cfg.training.use_cuda:
        gpu_id = str(cfg.training.gpu)
        if torch.cuda.is_available():
            try:
                gpu_id_int = int(gpu_id)
                if gpu_id_int < torch.cuda.device_count():
                    torch.cuda.set_device(gpu_id_int)
                    print(f"[Early Init] 提前设置默认GPU为: {gpu_id_int}")
            except:
                pass
    
    output_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
    
    src_dir = os.path.dirname(os.path.abspath(__file__))
    code_snapshot_dir = save_code_snapshot(output_dir, src_dir)
    
    git_info = get_git_info()
    
    if WANDB_AVAILABLE and cfg.wandb.enabled:
        wandb_config = OmegaConf.to_container(cfg, resolve=True)
        wandb_config["git"] = git_info
        
        wandb_kwargs = {
            "project": cfg.wandb.project,
            "name": cfg.experiment.name,
            "tags": cfg.wandb.tags + cfg.experiment.tags,
            "notes": cfg.wandb.notes or cfg.experiment.notes,
            "mode": cfg.wandb.mode,
            "config": wandb_config,
            "save_code": cfg.wandb.save_code,
            "resume": cfg.wandb.resume,
        }
        
        if cfg.wandb.entity:
            wandb_kwargs["entity"] = cfg.wandb.entity
        
        if hasattr(cfg.wandb, "dir") and cfg.wandb.dir:
            wandb_kwargs["dir"] = cfg.wandb.dir
            os.makedirs(cfg.wandb.dir, exist_ok=True)
        
        wandb.init(**wandb_kwargs)
        
        if cfg.wandb.save_code:
            import glob
            code_snapshot_path = Path(code_snapshot_dir)
            py_files = list(code_snapshot_path.rglob("*.py"))
            
            uploaded_count = 0
            for py_file in py_files:
                rel_path = py_file.relative_to(code_snapshot_path)
                wandb.save(str(py_file), base_path=str(code_snapshot_path))
                uploaded_count += 1
            
            print(f"✅ 代码已上传到wandb: {wandb.run.url if wandb.run else 'N/A'}")
            print(f"   已上传 {uploaded_count} 个Python文件（包括model目录）")
            
            if uploaded_count > 0:
                print("   上传的文件:")
                for py_file in py_files[:10]:
                    rel_path = py_file.relative_to(code_snapshot_path)
                    print(f"     - {rel_path}")
                if uploaded_count > 10:
                    print(f"     ... 还有 {uploaded_count - 10} 个文件")
        
        if git_info["is_dirty"] or git_info["untracked_files"]:
            print("⚠️  警告: 代码有未提交的更改，建议先提交代码再运行实验")
    elif cfg.wandb.enabled and not WANDB_AVAILABLE:
        print("⚠️  警告: wandb未安装，跳过wandb初始化。请运行: pip install wandb")
    
    config_dict = convert_config_to_dict(cfg)
    
    print("=" * 80)
    print("Experiment Configuration")
    print("=" * 80)
    for k, v in config_dict.items():
        if k != 'wandb':
            print(f"{k}: {v}")
    if git_info["commit_hash"] != "unknown":
        print(f"Git: {git_info['branch']}@{git_info['commit_hash']}")
    print("=" * 80)
    
    if config_dict['USE_CUDA']:
        gpu_id = int(config_dict['GPU'])
        
        if not torch.cuda.is_available():
            print(f"[Device] 警告: CUDA不可用，回退到CPU")
            device = torch.device('cpu')
        elif gpu_id >= torch.cuda.device_count():
            print(f"[Device] 警告: GPU {gpu_id} 不存在（系统只有 {torch.cuda.device_count()} 个GPU），回退到CPU")
            device = torch.device('cpu')
        else:
            torch.cuda.set_device(gpu_id)
            device = torch.device(f"cuda:{gpu_id}")
            
            current_device = torch.cuda.current_device()
            if current_device != gpu_id:
                print(f"⚠️  警告: 默认GPU设置失败! 期望: {gpu_id}, 实际: {current_device}")
                torch.cuda.set_device(gpu_id)
                current_device = torch.cuda.current_device()
            
            actual_gpu_name = torch.cuda.get_device_name(gpu_id)
            print(f"[Device] ✅ 强制使用GPU {gpu_id}: {actual_gpu_name}")
            print(f"        设备对象: {device}")
            print(f"        当前默认GPU索引: {current_device} (应该是 {gpu_id})")
            
            total_memory = torch.cuda.get_device_properties(gpu_id).total_memory / 1024**3
            allocated = torch.cuda.memory_allocated(gpu_id) / 1024**3
            cached = torch.cuda.memory_reserved(gpu_id) / 1024**3
            free_memory = total_memory - cached
            print(f"        GPU显存: 总计={total_memory:.2f}GB, 已分配={allocated:.2f}GB, 已缓存={cached:.2f}GB, 可用={free_memory:.2f}GB")
    else:
        device = torch.device('cpu')
        print(f"[Device] {device}")
    
    os.makedirs(config_dict['LOG'], exist_ok=True)
    
    data_path = config_dict['ROOT'] + "records_final.pkl"
    voc_path = config_dict['ROOT'] + "voc_final.pkl"
    ddi_adj_path = config_dict['ROOT'] + "ddi_A_final.pkl"
    ddi_mask_path = config_dict['ROOT'] + "ddi_mask_H.pkl"
    molecule_path = config_dict['ROOT'] + "atc3toSMILES.pkl"
    drug_smile_path = config_dict['ROOT'] + "drug_smile.pkl"
    smile_subs_path = config_dict['ROOT'] + "smile_sub_b.pkl"
    smile_sub_voc_path = config_dict['ROOT'] + "smile_sub_voc_b.pkl"
    smile_sub_degree_path = config_dict['ROOT'] + "smile_sub_degree_b.pkl"
    smile_sub_recency_path = config_dict['ROOT'] + "smile_sub_recency_b.pkl"
    
    ddi_adj = dill_load(ddi_adj_path)
    ddi_mask_H = dill_load(ddi_mask_path)
    data = dill_load(data_path)
    molecule = dill_load(molecule_path)
    voc = dill_load(voc_path)
    drug_smile_matrix = dill_load(drug_smile_path)
    smile_subs_matrix = dill_load(smile_subs_path)
    smile_sub_voc = dill_load(smile_sub_voc_path)
    smile_sub_degree = dill_load(smile_sub_degree_path)
    smile_sub_recency = dill_load(smile_sub_recency_path)
    
    seed_everything(config_dict['SEED'], device=device)
    
    if config_dict['USE_CUDA'] and device.type == 'cuda':
        gpu_id = device.index if device.index is not None else 0
        torch.cuda.set_device(gpu_id)
        print(f"[Main] 再次确认默认GPU: {torch.cuda.current_device()} (应该是 {gpu_id})")
    
    trainer = DrugTrainer(
        config_dict, device,
        (ddi_adj, ddi_mask_H, data, molecule, voc),
        (drug_smile_matrix, smile_subs_matrix, smile_sub_voc, smile_sub_degree, smile_sub_recency)
    )
    trainer.main()
    
    if config_dict['USE_CUDA'] and device.type == 'cuda':
        gpu_id = device.index if device.index is not None else 0
        allocated = torch.cuda.memory_allocated(gpu_id) / 1024**2
        cached = torch.cuda.memory_reserved(gpu_id) / 1024**2
        print(f"\n[最终检查] GPU {gpu_id} 显存使用: {allocated:.0f}MB 已分配, {cached:.0f}MB 已缓存")
    
    print("Everything is OK!")
    
    if WANDB_AVAILABLE and cfg.wandb.enabled and wandb.run:
        wandb.finish()


if __name__ == '__main__':
    main()
