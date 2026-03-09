#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2023/5/29 13:45
# @Author  : Anonymous
# @Site    : 
# @File    : utils.py
# @Software: PyCharm

# #Desc: several tools for train

import torch
import random
import dill
import sys
import time
import warnings
import numpy as np
from collections import defaultdict
from rdkit import Chem
from sklearn.metrics import (
    jaccard_score,
    roc_auc_score,
    precision_score,
    f1_score,
    average_precision_score,
)
from torch.utils.data import Dataset, DataLoader

def compute_disease_frequency(data, diag_voc):
    """(Documentation)"""
    disease_freq = defaultdict(int)
    
    for patient in data:
        for adm in patient:
            if len(adm) >= 1:
                diag_codes = adm[0]
                for diag_code in diag_codes:
                    disease_freq[diag_code] += 1
    
    return dict(disease_freq)

def generate_rare_disease_mask(disease_freq, diag_voc_size, rare_threshold=0.8, device=None):
    """(Documentation)"""
    if not disease_freq:
        return torch.zeros(diag_voc_size, dtype=torch.bool, device=device)
    
    frequencies = list(disease_freq.values())
    if not frequencies:
        return torch.zeros(diag_voc_size, dtype=torch.bool, device=device)
    
    threshold_value = np.percentile(frequencies, rare_threshold * 100)
    
    rare_mask = torch.zeros(diag_voc_size, dtype=torch.bool, device=device)
    for diag_code, freq in disease_freq.items():
        if diag_code < diag_voc_size and freq < threshold_value:
            rare_mask[diag_code] = True
    
    return rare_mask

def build_diag_cooccurrence_graph(data, diag_voc_size, min_cooccur=2):
    """(Documentation)"""
    cooccur_matrix = np.zeros((diag_voc_size, diag_voc_size), dtype=np.float32)
    
    for patient in data:
        for adm in patient:
            if len(adm) >= 1:
                diag_codes = list(set(adm[0]))
                for i, diag_i in enumerate(diag_codes):
                    for j, diag_j in enumerate(diag_codes):
                        if i != j and diag_i < diag_voc_size and diag_j < diag_voc_size:
                            cooccur_matrix[diag_i, diag_j] += 1
    
    cooccur_matrix[cooccur_matrix < min_cooccur] = 0
    
    if cooccur_matrix.max() > 0:
        cooccur_matrix = cooccur_matrix / cooccur_matrix.max()
    
    return cooccur_matrix


def build_cooccur_graph_for_geometric(diag_adj, device=None):
    """(Documentation)"""
    try:
        from torch_geometric.data import Data
        TORCH_GEOMETRIC_AVAILABLE = True
    except ImportError:
        TORCH_GEOMETRIC_AVAILABLE = False
    
    if diag_adj is None:
        return None
    
    if isinstance(diag_adj, np.ndarray):
        diag_adj = torch.FloatTensor(diag_adj)
    if device is not None:
        diag_adj = diag_adj.to(device)
    
    edge_index = torch.nonzero(diag_adj > 0, as_tuple=False).t().contiguous()
    edge_weight = diag_adj[edge_index[0], edge_index[1]]
    
    num_nodes = diag_adj.size(0)
    x = torch.arange(num_nodes, dtype=torch.long, device=edge_index.device).unsqueeze(1)
    
    if TORCH_GEOMETRIC_AVAILABLE:
        cooccur_graph = Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_weight
        )
    else:
        cooccur_graph = {
            'x': x,
            'edge_index': edge_index,
            'edge_attr': edge_weight
        }
    
    return cooccur_graph



def seed_everything(seed):
    """(Documentation)"""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def dill_load(path):
    return dill.load(open(path, "rb"))

def train_test_split(data, split_point):
    data_train = data[:split_point] 
    eval_len = int(len(data[split_point:]) / 2)
    data_test = data[split_point : split_point + eval_len] # valid
    data_eval = data[split_point + eval_len :] # test
    return data_train, data_test, data_eval


def ddi_rate_score(record, ddi_A):
    # ddi rate
    all_cnt = 0
    dd_cnt = 0
    for patient in record:
        for adm in patient:
            med_code_set = adm
            for i, med_i in enumerate(med_code_set):
                for j, med_j in enumerate(med_code_set):
                    if j <= i:
                        continue
                    all_cnt = all_cnt + 1
                    if ddi_A[med_i, med_j] == 1 or ddi_A[med_j, med_i] == 1:
                        dd_cnt = dd_cnt + 1
    if all_cnt == 0:
        return 0
    return dd_cnt / all_cnt



def ddi_rate_score2(record, path="../data/output/ddi_A_final.pkl"):
    # ddi rate
    ddi_A = dill.load(open(path, "rb"))
    all_cnt = 0
    dd_cnt = 0
    for patient in record:
        for adm in patient:
            med_code_set = adm
            for i, med_i in enumerate(med_code_set):
                for j, med_j in enumerate(med_code_set):
                    if j <= i:
                        continue
                    all_cnt += 1
                    if ddi_A[med_i, med_j] == 1 or ddi_A[med_j, med_i] == 1:
                        dd_cnt += 1
    if all_cnt == 0:
        return 0
    return dd_cnt / all_cnt


def sequence_output_process(output_logits, filter_token):
    pind = np.argsort(output_logits, axis=-1)[:, ::-1]

    out_list = []
    break_flag = False
    for i in range(len(pind)):
        if break_flag:
            break
        for j in range(pind.shape[1]):
            label = pind[i][j]
            if label in filter_token:
                break_flag = True
                break
            if label not in out_list:
                out_list.append(label)
                break
    y_pred_prob_tmp = []
    for idx, item in enumerate(out_list):
        y_pred_prob_tmp.append(output_logits[idx, item])
    sorted_predict = [
        x for _, x in sorted(zip(y_pred_prob_tmp, out_list), reverse=True)
    ]
    return out_list, sorted_predict


def sequence_metric(y_gt, y_pred, y_prob, y_label):
    def average_prc(y_gt, y_label):
        score = []
        for b in range(y_gt.shape[0]):
            target = np.where(y_gt[b] == 1)[0]
            out_list = y_label[b]
            inter = set(out_list) & set(target)
            prc_score = 0 if len(out_list) == 0 else len(inter) / len(out_list)
            score.append(prc_score)
        return score

    def average_recall(y_gt, y_label):
        score = []
        for b in range(y_gt.shape[0]):
            target = np.where(y_gt[b] == 1)[0]
            out_list = y_label[b]
            inter = set(out_list) & set(target)
            recall_score = 0 if len(target) == 0 else len(inter) / len(target)
            score.append(recall_score)
        return score

    def average_f1(average_prc, average_recall):
        score = []
        for idx in range(len(average_prc)):
            if (average_prc[idx] + average_recall[idx]) == 0:
                score.append(0)
            else:
                score.append(
                    2
                    * average_prc[idx]
                    * average_recall[idx]
                    / (average_prc[idx] + average_recall[idx])
                )
        return score

    def jaccard(y_gt, y_label):
        score = []
        for b in range(y_gt.shape[0]):
            target = np.where(y_gt[b] == 1)[0]
            out_list = y_label[b]
            inter = set(out_list) & set(target)
            union = set(out_list) | set(target)
            jaccard_score = 0 if union == 0 else len(inter) / len(union)
            score.append(jaccard_score)
        return np.mean(score)

    def f1(y_gt, y_pred):
        all_micro = []
        for b in range(y_gt.shape[0]):
            all_micro.append(f1_score(y_gt[b], y_pred[b], average="macro"))
        return np.mean(all_micro)

    def roc_auc(y_gt, y_pred_prob):
        all_micro = []
        for b in range(len(y_gt)):
            if np.sum(y_gt[b]) == 0:
                continue
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning)
                try:
                    all_micro.append(roc_auc_score(y_gt[b], y_pred_prob[b], average="macro"))
                except:
                    pass
        return np.mean(all_micro) if all_micro else 0.0

    def precision_auc(y_gt, y_prob):
        all_micro = []
        for b in range(len(y_gt)):
            if np.sum(y_gt[b]) == 0:
                continue
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning)
                try:
                    all_micro.append(
                        average_precision_score(y_gt[b], y_prob[b], average="macro")
                    )
                except:
                    pass
        return np.mean(all_micro) if all_micro else 0.0

    def precision_at_k(y_gt, y_prob_label, k):
        precision = 0
        for i in range(len(y_gt)):
            TP = 0
            for j in y_prob_label[i][:k]:
                if y_gt[i, j] == 1:
                    TP += 1
            precision += TP / k
        return precision / len(y_gt)

    try:
        auc = roc_auc(y_gt, y_prob)
    except ValueError:
        auc = 0
    p_1 = precision_at_k(y_gt, y_label, k=1)
    p_3 = precision_at_k(y_gt, y_label, k=3)
    p_5 = precision_at_k(y_gt, y_label, k=5)
    f1 = f1(y_gt, y_pred)
    prauc = precision_auc(y_gt, y_prob)
    ja = jaccard(y_gt, y_label)
    avg_prc = average_prc(y_gt, y_label)
    avg_recall = average_recall(y_gt, y_label)
    avg_f1 = average_f1(avg_prc, avg_recall)

    return ja, prauc, np.mean(avg_prc), np.mean(avg_recall), np.mean(avg_f1)





def create_atoms(mol, atom_dict):
    """Transform the atom types in a molecule (e.g., H, C, and O)
    into the indices (e.g., H=0, C=1, and O=2).
    Note that each atom index considers the aromaticity.
    """
    atoms = [a.GetSymbol() for a in mol.GetAtoms()]
    for a in mol.GetAromaticAtoms():
        i = a.GetIdx()
        atoms[i] = (atoms[i], "aromatic") 
    atoms = [atom_dict[a] for a in atoms]
    return np.array(atoms)


def create_ijbonddict(mol, bond_dict):
    """Create a dictionary, in which each key is a node ID
    and each value is the tuples of its neighboring node
    and chemical bond (e.g., single and double) IDs.
    """
    i_jbond_dict = defaultdict(lambda: [])
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bond = bond_dict[str(b.GetBondType())]
        i_jbond_dict[i].append((j, bond))
        i_jbond_dict[j].append((i, bond)) 
    return i_jbond_dict


def extract_fingerprints(radius, atoms, i_jbond_dict, fingerprint_dict, edge_dict):
    """Extract the fingerprints from a molecular graph
    based on Weisfeiler-Lehman algorithm.
    """

    if (len(atoms) == 1) or (radius == 0):
        nodes = [fingerprint_dict[a] for a in atoms]

    else:
        nodes = atoms
        i_jedge_dict = i_jbond_dict

        for _ in range(radius):

            """Update each node ID considering its neighboring nodes and edges.
            The updated node IDs are the fingerprint IDs.
            """
            nodes_ = []
            for i, j_edge in i_jedge_dict.items():
                neighbors = [(nodes[j], edge) for j, edge in j_edge] # [(node,edge)]
                fingerprint = (nodes[i], tuple(sorted(neighbors))) 
                nodes_.append(fingerprint_dict[fingerprint])

            """Also update each edge ID considering
            its two nodes on both sides.
            """
            i_jedge_dict_ = defaultdict(lambda: [])
            for i, j_edge in i_jedge_dict.items():
                for j, edge in j_edge:
                    both_side = tuple(sorted((nodes[i], nodes[j])))
                    edge = edge_dict[(both_side, edge)]
                    i_jedge_dict_[i].append((j, edge))

            nodes = nodes_
            i_jedge_dict = i_jedge_dict_

    return np.array(nodes)

def buildMPNN(molecule, med_voc, radius=1, device="cpu:0"):

    atom_dict = defaultdict(lambda: len(atom_dict)) 
    bond_dict = defaultdict(lambda: len(bond_dict))
    fingerprint_dict = defaultdict(lambda: len(fingerprint_dict))
    edge_dict = defaultdict(lambda: len(edge_dict))
    MPNNSet, average_index = [], []

    for index, atc3 in med_voc.items():

        smilesList = list(molecule[atc3])
        """Create each data with the above defined functions."""
        counter = 0  # counter how many drugs are under that ATC-3
        for smiles in smilesList:
            try:
                mol = Chem.AddHs(Chem.MolFromSmiles(smiles)) # 
                atoms = create_atoms(mol, atom_dict) 
                molecular_size = len(atoms)
                i_jbond_dict = create_ijbonddict(mol, bond_dict)
                fingerprints = extract_fingerprints(
                    radius, atoms, i_jbond_dict, fingerprint_dict, edge_dict
                ) 
                adjacency = Chem.GetAdjacencyMatrix(mol)
                for _ in range(adjacency.shape[0] - fingerprints.shape[0]):
                    fingerprints = np.append(fingerprints, 1) 

                fingerprints = torch.LongTensor(fingerprints).to(device)
                adjacency = torch.FloatTensor(adjacency).to(device)
                MPNNSet.append((fingerprints, adjacency, molecular_size)) 
                counter += 1
            except:
                continue

        average_index.append(counter)
        """Transform the above each data of numpy
        to pytorch tensor on a device (i.e., CPU or GPU).
        """

    N_fingerprint = len(fingerprint_dict)
    # transform into projection matrix
    n_col = sum(average_index)
    n_row = len(average_index)

    average_projection = np.zeros((n_row, n_col)) # drug-smile relation matrix
    col_counter = 0
    for i, item in enumerate(average_index):
        if item > 0:
            average_projection[i, col_counter : col_counter + item] = 1 / item
        col_counter += item

    return MPNNSet, N_fingerprint, torch.FloatTensor(average_projection)



def llprint(message):
    sys.stdout.write(message)
    sys.stdout.flush()


def get_indices(adjacency_matrix):
    nonzero_column_indices = torch.nonzero(adjacency_matrix, as_tuple=False)[:, 1]
    lens = list(torch.sum(adjacency_matrix, dim=1).long().cpu().numpy())
    return nonzero_column_indices, lens

def get_nonzero_values(matrix):
    nonzero_values = torch.masked_select(matrix, matrix != 0)
    return nonzero_values


def calculate_metrics(y_gt, y_pred, y_prob):
    def jaccard(y_gt, y_pred):
        score = []
        for b in range(y_gt.shape[0]):
            target = np.where(y_gt[b] == 1)[0]
            out_list = np.where(y_pred[b] == 1)[0]
            inter = set(out_list) & set(target)
            union = set(out_list) | set(target)
            jaccard_score = 0 if len(union) == 0 else len(inter) / len(union)
            score.append(jaccard_score)
        return np.mean(score)

    def average_prc(y_gt, y_pred):
        score = []
        for b in range(y_gt.shape[0]):
            target = np.where(y_gt[b] == 1)[0]
            out_list = np.where(y_pred[b] == 1)[0]
            inter = set(out_list) & set(target)
            prc_score = 0 if len(out_list) == 0 else len(inter) / len(out_list)
            score.append(prc_score)
        return score

    def average_recall(y_gt, y_pred):
        score = []
        for b in range(y_gt.shape[0]):
            target = np.where(y_gt[b] == 1)[0]
            out_list = np.where(y_pred[b] == 1)[0]
            inter = set(out_list) & set(target)
            recall_score = 0 if len(target) == 0 else len(inter) / len(target)
            score.append(recall_score)
        return score

    def average_f1(average_prc, average_recall):
        score = []
        for idx in range(len(average_prc)):
            if average_prc[idx] + average_recall[idx] == 0:
                score.append(0)
            else:
                score.append(
                    2
                    * average_prc[idx]
                    * average_recall[idx]
                    / (average_prc[idx] + average_recall[idx])
                )
        return score

    def f1(y_gt, y_pred):
        all_micro = []
        for b in range(y_gt.shape[0]):
            all_micro.append(f1_score(y_gt[b], y_pred[b], average="macro"))
        return np.mean(all_micro)

    def roc_auc(y_gt, y_prob):
        all_micro = []
        for b in range(len(y_gt)):
            if np.sum(y_gt[b]) == 0:
                continue
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning)
                try:
                    all_micro.append(roc_auc_score(y_gt[b], y_prob[b], average="macro"))
                except:
                    pass
        return np.mean(all_micro) if all_micro else 0.0

    def precision_auc(y_gt, y_prob):
        all_micro = []
        for b in range(len(y_gt)):
            if np.sum(y_gt[b]) == 0:
                continue
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning)
                try:
                    all_micro.append(
                        average_precision_score(y_gt[b], y_prob[b], average="macro")
                    )
                except:
                    pass
        return np.mean(all_micro) if all_micro else 0.0

    def precision_at_k(y_gt, y_prob, k=3):
        precision = 0
        sort_index = np.argsort(y_prob, axis=-1)[:, ::-1][:, :k]
        for i in range(len(y_gt)):
            TP = 0
            for j in range(len(sort_index[i])):
                if y_gt[i, sort_index[i, j]] == 1:
                    TP = TP + 1
            precision = precision + TP / len(sort_index[i])
        return precision / len(y_gt)

    # roc_auc
    try:
        auc = roc_auc(y_gt, y_prob)
    except:
        auc = 0
    # precision
    p_1 = precision_at_k(y_gt, y_prob, k=1)
    p_3 = precision_at_k(y_gt, y_prob, k=3)
    p_5 = precision_at_k(y_gt, y_prob, k=5)
    # macro f1
    f1 = f1(y_gt, y_pred)
    # precision
    prauc = precision_auc(y_gt, y_prob)
    # jaccard
    ja = jaccard(y_gt, y_pred)
    # pre, recall, f1
    avg_prc = average_prc(y_gt, y_pred)
    avg_recall = average_recall(y_gt, y_pred)
    avg_f1 = average_f1(avg_prc, avg_recall)

    return ja, prauc, np.mean(avg_prc), np.mean(avg_recall), np.mean(avg_f1), auc


def build_map(b_map, max=None):
    batch_size, b_len = b_map.size()
    if max is None:
        max = b_map.max() + 1
    device = b_map.device
    b_map_ = torch.zeros(batch_size, b_len, max, device=device)
    b_map_.scatter_(2, b_map.unsqueeze(2), 1.)
    b_map_.requires_grad=False
    return b_map_


def split_sequence(sequences, step=1):
    split_data_list = []
    for patient in sequences:
        split_data = []
        for i in range(len(patient) - step + 1):
            split_data.append(patient[0:i+step])
        split_data_list.extend(split_data)
    return split_data_list

def convert_batch_dataset(data_train, data_valid, data_test):
    dataset_train, dataset_valid, dataset_test = split_sequence(data_train), split_sequence(data_valid), split_sequence(data_test)
    dataset_train, dataset_valid, dataset_test = MyDataset(dataset_train), MyDataset(dataset_valid), MyDataset(dataset_test)
    return dataset_train, dataset_valid, dataset_test

class MyDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index]


def get_dataloader(dataset, batch_size, shuffle=False):
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_fn_dict,
    )

    return dataloader

def max_lengh(sequence):
    max_length = max(len(subseq) for subseq_list in sequence for subseq in subseq_list)

    padded_sequence = []
    for subseq_list in sequence:
        padded_subseq_list = []
        for subseq in subseq_list:
            padded_subseq = subseq + [-1] * (max_length - len(subseq))
            padded_subseq_list.append(padded_subseq)
        padded_sequence.append(padded_subseq_list)
    padded_sequence = [torch.tensor(i) for i in padded_sequence]
    res = torch.nn.utils.rnn.pad_sequence(padded_sequence, batch_first=True, padding_value=-1) 
    return res


def collate_fn_dict(batch):
    diags, procs, meds = [], [], [] # [[ [1,2], [2,4,3]], [[1,2], [2,4],[3,3]] ];
    for patient in batch:
        diag = [visit[0] for visit in patient] # [[1,2], [2,3]]; start from one
        proc = [visit[1] for visit in patient]
        med = [visit[2] for visit in patient]
        diags.append(diag), procs.append(proc), meds.append(med)
    diags = max_lengh(diags)
    procs = max_lengh(procs)
    meds = max_lengh(meds)

    return diags, procs, meds # B,max_visit, max_code


def get_last_visit(hidden_states, mask):
    """Gets the last visit from the sequence model.

    Args:
        hidden_states: [batch size, seq len, hidden_size]
        mask: [batch size, seq len]

    Returns:
        last_visit: [batch size, hidden_size]
    """
    mask = mask.long()
    last_visit = torch.sum(mask, 1) - 1
    last_visit = last_visit.unsqueeze(-1)
    last_visit = last_visit.expand(-1, hidden_states.shape[1] * hidden_states.shape[2])
    last_visit = torch.reshape(last_visit, hidden_states.shape)
    last_hidden_states = torch.gather(hidden_states, 1, last_visit)
    last_hidden_state = last_hidden_states[:, 0, :]
    return last_hidden_state



def get_n_params(model):
    pp=0
    for p in list(model.parameters()):
        nn=1
        for s in list(p.size()):
            nn = nn*s
        pp += nn
    return pp


class Timer:
    """(Documentation)"""
    def __init__(self, name="Timer"):
        self.name = name
        self.times = {}
        self.counts = {}
        self.start_times = {}
        
    def start(self, stage_name):
        """(Documentation)"""
        self.start_times[stage_name] = time.time()
        
    def stop(self, stage_name):
        """(Documentation)"""
        if stage_name not in self.start_times:
            return 0
        elapsed = time.time() - self.start_times[stage_name]
        
        if stage_name not in self.times:
            self.times[stage_name] = 0
            self.counts[stage_name] = 0
        self.times[stage_name] += elapsed
        self.counts[stage_name] += 1
        
        del self.start_times[stage_name]
        return elapsed
    
    def get_avg_time(self, stage_name):
        """(Documentation)"""
        if stage_name not in self.times or self.counts[stage_name] == 0:
            return 0
        return self.times[stage_name] / self.counts[stage_name]
    
    def get_total_time(self, stage_name):
        """(Documentation)"""
        return self.times.get(stage_name, 0)
    
    def reset(self):
        """(Documentation)"""
        self.times = {}
        self.counts = {}
        self.start_times = {}
    
    def summary(self, top_n=None):
        """(Documentation)"""
        if not self.times:
            print(f"\n[{self.name}] 无计时数据")
            return
        
        print(f"\n{'='*80}")
        print(f"[{self.name}] 时间统计摘要")
        print(f"{'='*80}")
        print(f"{'阶段名称':<40} {'总时间(s)':<12} {'调用次数':<10} {'平均时间(s)':<12}")
        print(f"{'-'*80}")
        
        sorted_items = sorted(self.times.items(), key=lambda x: x[1], reverse=True)
        if top_n:
            sorted_items = sorted_items[:top_n]
        
        total_time = sum(self.times.values())
        for stage_name, total_t in sorted_items:
            count = self.counts[stage_name]
            avg_t = total_t / count if count > 0 else 0
            percentage = (total_t / total_time * 100) if total_time > 0 else 0
            print(f"{stage_name:<40} {total_t:<12.4f} {count:<10} {avg_t:<12.6f} ({percentage:.1f}%)")
        
        print(f"{'-'*80}")
        print(f"{'总计':<40} {total_time:<12.4f}")
        print(f"{'='*80}\n")


class TimerContext:
    """(Documentation)"""
    def __init__(self, timer, stage_name, verbose=False):
        self.timer = timer
        self.stage_name = stage_name
        self.verbose = verbose
        
    def __enter__(self):
        self.timer.start(self.stage_name)
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        elapsed = self.timer.stop(self.stage_name)
        if self.verbose:
            print(f"[计时] {self.stage_name}: {elapsed:.4f}秒")
        return False


def topk_precision(y_gt, y_prob, k=20):
    """(Documentation)"""
    precision_scores = []
    for i in range(len(y_gt)):
        true_labels = np.where(y_gt[i] == 1)[0]
        if len(true_labels) == 0:
            continue
        
        topk_indices = np.argsort(y_prob[i])[-k:]
        n_correct = len(np.intersect1d(true_labels, topk_indices))
        precision_k = n_correct / min(len(true_labels), k)
        precision_scores.append(precision_k)
    
    return np.mean(precision_scores) if precision_scores else 0.0


def topk_acc(y_gt, y_prob, k=20):
    """(Documentation)"""
    if len(y_gt) == 0:
        return 0.0
    
    total_labels = 0
    correct_labels = 0
    
    for i in range(len(y_gt)):
        true_labels = np.where(y_gt[i] == 1)[0]
        if len(true_labels) == 0:
            continue
        
        topk_indices = np.argsort(y_prob[i])[-k:]
        
        for label in true_labels:
            total_labels += 1
            if label in topk_indices:
                correct_labels += 1
    
    return correct_labels / total_labels if total_labels > 0 else 0.0


if __name__ == '__main__':
    pass
