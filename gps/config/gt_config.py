from torch_geometric.graphgym.register import register_config
from yacs.config import CfgNode as CN


@register_config("cfg_gt")
def set_cfg_gt(cfg):
    """Configuration for Graph Transformer-style models, e.g.:
    - Spectral Attention Network (SAN) Graph Transformer.
    - "vanilla" Transformer / Performer.
    - General Powerful Scalable (GPS) Model.
    """

    # Positional encodings argument group
    cfg.gt = CN()

    # Type of Graph Transformer layer to use
    cfg.gt.layer_type = "SANLayer"

    # Number of Transformer layers in the model
    cfg.gt.layers = 3

    # Number of attention heads in the Graph Transformer
    cfg.gt.n_heads = 8

    # Size of the hidden node and edge representation
    cfg.gt.dim_hidden = 64

    # Full attention SAN transformer including all possible pairwise edges
    cfg.gt.full_graph = True

    # SAN real vs fake edge attention weighting coefficient
    cfg.gt.gamma = 1e-5

    # Histogram of in-degrees of nodes in the training set used by PNAConv.
    # Used when `gt.layer_type: PNAConv+...`. If empty it is precomputed during
    # the dataset loading process.
    cfg.gt.pna_degrees = []

    # Dropout in feed-forward module.
    cfg.gt.dropout = 0.0

    # Dropout in self-attention.
    cfg.gt.attn_dropout = 0.0

    cfg.gt.layer_norm = False

    cfg.gt.batch_norm = True

    cfg.gt.residual = True

    # BigBird model/GPS-BigBird layer.
    cfg.gt.bigbird = CN()

    cfg.gt.bigbird.attention_type = "block_sparse"

    cfg.gt.bigbird.chunk_size_feed_forward = 0

    cfg.gt.bigbird.is_decoder = False

    cfg.gt.bigbird.add_cross_attention = False

    cfg.gt.bigbird.hidden_act = "relu"

    cfg.gt.bigbird.max_position_embeddings = 128

    cfg.gt.bigbird.use_bias = False

    cfg.gt.bigbird.num_random_blocks = 3

    cfg.gt.bigbird.block_size = 3

    cfg.gt.bigbird.layer_norm_eps = 1e-6

    # Gated DeltaNet specific options.
    cfg.gt.pe_dim_x = 16
    cfg.gt.pe_dim_rwse = 6
    cfg.gt.pe_dim_lap = 6
    cfg.gt.pe_dim_deg = 4
    cfg.gt.gdn_short_conv = False
    cfg.gt.gdn_head_dim = 16
    cfg.gt.gdn_expand_v = 2
    cfg.gt.dual_fla = True
    cfg.gt.perm_ensemble = 1
    cfg.gt.perm_pct = 20
    cfg.gt.perm_lambda = 0.01
    cfg.gt.gdn_fusion = "gate"  # "sum", "gate", or "dense"
    cfg.gt.pe_dim_kdfs = 4
    cfg.gt.pe_dim_landmark = 16

    # Polynormer-specific options.
    cfg.gt.local_layers = 5
    cfg.gt.global_layers = 2
    cfg.gt.in_dropout = 0.15
    cfg.gt.global_dropout = -1.0  # -1 means same as gt.dropout
    cfg.gt.beta = -1.0  # <0 => learnable; >=0 => fixed constant
    cfg.gt.pre_ln = False
    cfg.gt.qk_shared = True
    cfg.gt.activation = "relu"  # "relu", "elu", "lrelu_01", "none", etc.
