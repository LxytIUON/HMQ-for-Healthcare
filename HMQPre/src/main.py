#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import shutil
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

# from utils import seed_everything, dill_load
# from trainer import DiseaseTrainer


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
    flat_config['RATIO'] = cfg.training.ratio
    
    flat_config['SEED'] = cfg.training.seed
    flat_config['USE_CUDA'] = cfg.training.use_cuda
    flat_config['GPU'] = str(cfg.training.gpu)
    flat_config['EPOCH'] = cfg.training.epochs
    flat_config['DIM'] = cfg.model.embed_dim
    flat_config['LR'] = cfg.training.lr
    flat_config['BATCH'] = cfg.training.batch_size
    flat_config['WD'] = cfg.training.weight_decay
    flat_config['HIST'] = cfg.training.hist
    flat_config['GRAD_CLIP'] = cfg.training.grad_clip
    flat_config['ENABLE_GRAD_CHECK'] = cfg.training.enable_grad_check
    
    flat_config['EHR_ATTE'] = cfg.model.ehr.use_attention
    flat_config['EHR_patch_encoder'] = cfg.model.ehr.patch_encoder
    flat_config['EHR_inter_model'] = cfg.model.ehr.inter_model
    
    flat_config['USE_DIAG_VQ'] = cfg.model.get('use_diag_vq', False)
    flat_config['USE_CONDITIONAL_VQ'] = cfg.model.get('use_conditional_vq', False)
    flat_config['USE_GRAPH_ENHANCE'] = cfg.model.get('use_graph_enhance', False)
    flat_config['GRAPH_NUM_LAYERS'] = cfg.model.get('graph_num_layers', 2)
    
    if hasattr(cfg.model, 'diag_vq'):
        diag_vq_cfg = cfg.model.diag_vq
        flat_config['diag_vq'] = {
            'Cq': diag_vq_cfg.get('Cq', 32),
            'Vq': diag_vq_cfg.get('Vq', 64),
            'Vq_common': diag_vq_cfg.get('Vq_common', 128),
            'Vq_rare': diag_vq_cfg.get('Vq_rare', 64),
            'num_scales': diag_vq_cfg.get('num_scales', 4),
            'using_znorm': diag_vq_cfg.get('using_znorm', True),
            'beta': diag_vq_cfg.get('beta', 0.25),
            'dropout': diag_vq_cfg.get('dropout', 0.1),
            'use_layer_norm': diag_vq_cfg.get('use_layer_norm', True),
            'residual_scale': diag_vq_cfg.get('residual_scale', 0.5),
            'rare_threshold': diag_vq_cfg.get('rare_threshold', 0.8),
            'rare_loss_weight': diag_vq_cfg.get('rare_loss_weight', 2.0),
            'min_cooccur': diag_vq_cfg.get('min_cooccur', 2),
            'vq_rate': diag_vq_cfg.get('vq_rate', 0.1),
        }
    else:
        flat_config['diag_vq'] = {}
    
    if hasattr(cfg.model.ehr, 'patch_encoder_params'):
        flat_config['patch_encoder_params'] = OmegaConf.to_container(cfg.model.ehr.patch_encoder_params, resolve=True)
    else:
        flat_config['patch_encoder_params'] = {}
    
    flat_config['FASEFORMER'] = cfg.model.sequence.use_fastformer
    
    
    flat_config['TOPK'] = cfg.model.topk
    
    if hasattr(cfg.model, 'pretrained_drug_emb'):
        flat_config['USE_PRETRAINED_DRUG_EMB'] = cfg.model.pretrained_drug_emb.enabled
        flat_config['PRETRAINED_DRUG_EMB_PATH'] = cfg.model.pretrained_drug_emb.path
        flat_config['DRUG_EMB_FUSION'] = cfg.model.pretrained_drug_emb.fusion_mode
        flat_config['FREEZE_PRETRAINED_DRUG_EMB'] = cfg.model.pretrained_drug_emb.freeze
        flat_config['PRETRAINED_DRUG_WEIGHT'] = cfg.model.pretrained_drug_emb.weight
        flat_config['DRUG_AGGREGATION'] = cfg.model.pretrained_drug_emb.aggregation
    else:
        flat_config['USE_PRETRAINED_DRUG_EMB'] = False
        flat_config['PRETRAINED_DRUG_EMB_PATH'] = ""
        flat_config['DRUG_EMB_FUSION'] = 'weighted'
        flat_config['FREEZE_PRETRAINED_DRUG_EMB'] = False
        flat_config['PRETRAINED_DRUG_WEIGHT'] = 0.7
        flat_config['DRUG_AGGREGATION'] = 'sum'
    
    flat_config['USE_RARE_BCE'] = cfg.model.get('use_rare_bce', False)
    flat_config['RARE_BCE_WEIGHT'] = cfg.model.get('rare_bce_weight', 2.0)
    flat_config['USE_RARE_OVERSAMPLE'] = cfg.model.get('use_rare_oversample', False)
    flat_config['RARE_OVERSAMPLE_MULT'] = cfg.model.get('rare_oversample_mult', 2)

    flat_config['USE_NEW_DIAG_HEAD'] = cfg.model.get('use_new_diag_head', True)
    flat_config['LOGIT_TEMPERATURE'] = cfg.model.get('logit_temperature', 1.0)
    
    flat_config['USE_COOCCUR_CLASSIFIER'] = cfg.model.get('use_cooccur_classifier', False)
    if hasattr(cfg.model, 'cooccur_classifier'):
        cooccur_cfg = cfg.model.cooccur_classifier
        flat_config['cooccur_classifier'] = {
            'temperature_init': cooccur_cfg.get('temperature_init', 1.0),
            'gnn_layers': cooccur_cfg.get('gnn_layers', 2),
            'know_mask_rate': cooccur_cfg.get('know_mask_rate', 0.0),
        }
    else:
        flat_config['cooccur_classifier'] = {}
    
    flat_config['USE_ENHANCED_QUERY'] = cfg.model.get('use_enhanced_query', False)
    
    flat_config['USE_LABEL_SMOOTHING'] = cfg.model.get('use_label_smoothing', False)
    flat_config['LABEL_SMOOTHING'] = cfg.model.get('label_smoothing', 0.1)
    
    task_name = cfg.project.task
    if flat_config['EHR_ATTE']:
        task_name = flat_config['MODEL'] + task_name + f"_EHR_{flat_config['EHR_patch_encoder']}_{flat_config['EHR_inter_model']}"
    if flat_config['FASEFORMER']:
        task_name = flat_config['MODEL'] + task_name + "_FF"
    if flat_config['USE_PRETRAINED_DRUG_EMB']:
        task_name = task_name + f"_PT_{flat_config['DRUG_EMB_FUSION']}"
    task_name = task_name + f"_DIAG_{flat_config['LR']}"
    flat_config['TASK'] = task_name
    
    if WANDB_AVAILABLE and cfg.wandb.enabled:
        flat_config['wandb'] = OmegaConf.to_container(cfg.wandb, resolve=True)
    
    return flat_config


@hydra.main(version_base=None, config_path=".", config_name="config")
def main(cfg: DictConfig):
    """(Documentation)"""
    
    if cfg.training.use_cuda:
        gpu_id = str(cfg.training.gpu)
        if "CUDA_VISIBLE_DEVICES" not in os.environ:
            os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
            print(f"✅ 设置 CUDA_VISIBLE_DEVICES={gpu_id}")
        else:
            existing_gpu = os.environ.get("CUDA_VISIBLE_DEVICES")
            if existing_gpu != gpu_id:
                print(f"⚠️  警告: CUDA_VISIBLE_DEVICES已设置为 {existing_gpu}，但配置要求 {gpu_id}")
                print(f"   将使用环境变量中的GPU: {existing_gpu}")
            else:
                print(f"✅ CUDA_VISIBLE_DEVICES={gpu_id} (已设置)")
    
    import torch
    from utils import seed_everything, dill_load
    from trainer import DiseaseTrainer
    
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
        if "CUDA_VISIBLE_DEVICES" not in os.environ:
            os.environ["CUDA_VISIBLE_DEVICES"] = config_dict['GPU']
        device = torch.device("cuda:0")
        torch.cuda.set_device(0)
        actual_gpu_id = torch.cuda.current_device()
        actual_gpu_name = torch.cuda.get_device_name(actual_gpu_id)
        print(f"[Device] {device} (物理GPU: {config_dict['GPU']}, 逻辑GPU: {actual_gpu_id}, 设备名: {actual_gpu_name})")
    else:
        device = torch.device('cpu')
        print(f"[Device] {device}")
    
    os.makedirs(config_dict['LOG'], exist_ok=True)
    
    data_path = config_dict['ROOT'] + "records_final.pkl"
    voc_path = config_dict['ROOT'] + "voc_final.pkl"
    
    data = dill_load(data_path)
    voc = dill_load(voc_path)
    
    seed_everything(config_dict['SEED'])
    
    trainer = DiseaseTrainer(
        config_dict, device,
        (data, voc)
    )
    trainer.main()
    
    print("Everything is OK!")
    
    if WANDB_AVAILABLE and cfg.wandb.enabled and wandb.run:
        wandb.finish()


if __name__ == '__main__':
    main()
