"""(Documentation)"""
import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    from torch_geometric.nn import GCNConv
    TORCH_GEOMETRIC_AVAILABLE = True
except ImportError:
    TORCH_GEOMETRIC_AVAILABLE = False
    print("Warning: torch_geometric not available, using fallback implementation")


class CooccurCosineClassifier(nn.Module):
    """(Documentation)"""
    def __init__(self, emb_dim, num_classes, temperature_init=1.0, cooccur_gnn_layers=2, know_mask_rate=0.0):
        super(CooccurCosineClassifier, self).__init__()
        self.emb_dim = emb_dim
        self.num_classes = num_classes
        self.temperature_init = temperature_init
        self.cooccur_gnn_layers = cooccur_gnn_layers
        self.know_mask_rate = know_mask_rate
        
        self.cosine_linear = nn.Linear(emb_dim, num_classes, bias=False)
        
        self.temperature = nn.Parameter(torch.FloatTensor([temperature_init]))
        
        if TORCH_GEOMETRIC_AVAILABLE and cooccur_gnn_layers > 0:
            self.cooccur_convs = nn.ModuleList()
            self.bns = nn.ModuleList()
            for i in range(cooccur_gnn_layers):
                self.cooccur_convs.append(
                    GCNConv(in_channels=emb_dim, out_channels=emb_dim, add_self_loops=False)
                )
                self.bns.append(nn.BatchNorm1d(emb_dim))
            self.use_gcn = True
        else:
            self.use_gcn = False
            if cooccur_gnn_layers > 0:
                print("Warning: torch_geometric not available, GCN layers will be skipped")
        
        self._init_weight()
    
    def _init_weight(self):
        """(Documentation)"""
        nn.init.xavier_uniform_(self.cosine_linear.weight)
        nn.init.constant_(self.temperature, self.temperature_init)
    
    def filter_adj(self, row, col, edge_attr, mask):
        """(Documentation)"""
        return row[mask], col[mask], None if edge_attr is None else edge_attr[mask]
    
    def forward(self, query, diag_emb, cooccur_matrix=None):
        """(Documentation)"""
        assert query.dim() == 2, f"query should be 2D, got {query.dim()}D"
        batch_size = query.size(0)
        
        if cooccur_matrix is None or not self.use_gcn:
            weight_norm = F.normalize(diag_emb, p=2, dim=1)  # (num_classes, emb_dim)
            input_norm = F.normalize(query, p=2, dim=1)  # (batch_size, emb_dim)
            logits = self.temperature * torch.mm(input_norm, weight_norm.T)  # (batch_size, num_classes)
            return logits
        
        if hasattr(cooccur_matrix, 'edge_index'):
            edge_index = cooccur_matrix.edge_index
            edge_weight = getattr(cooccur_matrix, 'edge_attr', None)
            x_indices = getattr(cooccur_matrix, 'x', None)
        else:
            edge_index = cooccur_matrix.get('edge_index', None)
            edge_weight = cooccur_matrix.get('edge_attr', None)
            x_indices = cooccur_matrix.get('x', None)
        
        if edge_index is None:
            weight_norm = F.normalize(diag_emb, p=2, dim=1)
            input_norm = F.normalize(query, p=2, dim=1)
            logits = self.temperature * torch.mm(input_norm, weight_norm.T)
            return logits
        
        if self.know_mask_rate > 0.0 and self.training:
            row, col = edge_index
            mask = torch.rand(row.size(0), device=edge_index.device) >= self.know_mask_rate
            mask[row > col] = False
            row, col, edge_weight = self.filter_adj(row, col, edge_weight, mask)
            edge_index = torch.stack([row, col], dim=0)
        
        if x_indices is not None:
            cosine_weight = self.cosine_linear.weight  # (num_classes, emb_dim)
            x = torch.index_select(cosine_weight, 0, x_indices.squeeze())
        else:
            x = diag_emb  # (num_classes, emb_dim)
        
        for i, conv in enumerate(self.cooccur_convs):
            x = F.relu(conv(x, edge_index, edge_weight))
            x = self.bns[i](x)
        
        weight_norm = F.normalize(x, p=2, dim=1)  # (num_classes, emb_dim)
        input_norm = F.normalize(query, p=2, dim=1)  # (batch_size, emb_dim)
        logits = self.temperature * torch.mm(input_norm, weight_norm.T)  # (batch_size, num_classes)
        
        return logits

