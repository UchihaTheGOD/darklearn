"""darklearn — pure-stdlib Python library for training ML and LLM models.

No external dependencies. Tensor + autograd + nn + optim + data, plus
DarkCore (darkcore.py): our own tiled/fused/tape engine with an
optional C core (built by scripts/build_c.py, never required).
Day 3: 0.1.0-day3. Day 4: 0.1.0-day4. Day 5: 0.1.0-day5. Day 6: 0.1.0-day6. Day 7: 0.1.0-day7. Day 8: 0.1.0-day8. Day 9: 0.1.0-day9. Day 10: 0.1.0-day10. Day 11: 0.1.0-day11. Day 12: 0.1.0-day12. Day 13: 0.1.0-day13. Day 14: 0.1.0-day14. Day 15: 0.1.0-day15. Day 16: 0.1.0-day16. Day 17: 0.1.0-day17. Day 18: 0.1.0-day18. Day 19: 0.1.0-day19. Day 20: 0.1.0-day20. Day 21: 0.1.0-day21. Day 22: 0.1.0-day22. Day 23: 0.1.0-day23. Day 24: 0.1.0-day24. Day 25: 0.1.0-day25. Day 26: 0.1.0-day26. Day 27: 0.1.0-day27. Day 28: 0.1.0-day28. See docs/ROADMAP.md for the 6–7 month plan.
"""

from .tensor import Tensor
from .autograd import Value, backward, gradcheck
from .generate import beam_search, generate
from .nn import (Module, Linear, ReLU, Tanh, Sigmoid, GELU, Dropout,
                 Embedding, LayerNorm, sinusoidal_positional_encoding,
                 scaled_dot_product_attention, MultiHeadAttention,
                 TransformerBlock,
                 Sequential, MSELoss, mse_loss, CrossEntropyLoss, BCELoss)
from .optim import (Optimizer, SGD, Adam, AdamW, StepLR, CosineAnnealingLR,
                    clip_grad_norm_)
from .data import (Dataset, MappedDataset, Subset, TensorDataset,
                 DataLoader, split_dataset, Normalize, TextDataset)
from .tokenizer import BPETokenizer
from .trainer import Trainer, EarlyStopping
from .checkpoint import (load_checkpoint, load_state_dict,
                         load_tokenizer_state, save_checkpoint,
                         state_dict, tokenizer_state)
from .darkcore import (Tape, CoreTensor, BufferPool, matmul_tiled,
                       matmul_rows, matmul, matmul_t_c, matmul_fwd_c,
                       matmul_grads_c,
                       matmul_t_grads_c, mul_grads_c,
                       mul_grads_broadcast_c, accum_into_c,
                       reduce_rows_c, gelu_grads_c,
                       broadcast_op_c, gelu_fwd_c, scalar_grad_c,
                       scalar_op_c,
                       layer_norm_fwd_c, layer_norm_grads_c,
                       softmax_grads_c, softmax_fwd_c,
                       narrow_grad_c, narrow_scatter_into_c, tanh_fwd_c, tanh_grads_c, unary_fwd_c, unary_grads_c, adam_step_c, clip_grads_c, narrow_fwd_c, sum_all_c,
                       fused_linear_relu,
                       fused_sgd_step, fused_sgd_step_py,
                       fused_sgd_step_c, C_AVAILABLE, c_available)

__version__ = "0.1.0-day30"

__all__ = [
    "__version__",
    "Tensor", "Value", "backward", "gradcheck", "generate", "beam_search",
    "Module", "Linear", "ReLU", "Tanh", "Sigmoid", "GELU", "Dropout",
    "Embedding", "LayerNorm", "sinusoidal_positional_encoding",
    "scaled_dot_product_attention", "MultiHeadAttention",
    "TransformerBlock",
    "Sequential", "MSELoss", "mse_loss", "CrossEntropyLoss", "BCELoss",
    "Optimizer", "SGD", "Adam", "AdamW", "StepLR", "CosineAnnealingLR",
    "clip_grad_norm_",
    "Dataset", "MappedDataset", "Subset", "TensorDataset", "DataLoader",
    "split_dataset", "Normalize", "TextDataset",
    "BPETokenizer",
    "Trainer", "EarlyStopping",
    "state_dict", "load_state_dict", "tokenizer_state",
    "load_tokenizer_state", "save_checkpoint", "load_checkpoint",
    "Tape", "CoreTensor", "BufferPool", "matmul_tiled", "matmul_rows",
    "matmul", "matmul_t_c", "matmul_fwd_c", "matmul_grads_c", "matmul_t_grads_c", "mul_grads_c", "mul_grads_broadcast_c", "accum_into_c", "reduce_rows_c", "gelu_grads_c", "gelu_fwd_c", "broadcast_op_c", "scalar_grad_c", "scalar_op_c", "layer_norm_fwd_c", "layer_norm_grads_c", "softmax_grads_c", "softmax_fwd_c", "narrow_grad_c", "narrow_scatter_into_c", "tanh_fwd_c", "tanh_grads_c", "unary_fwd_c", "unary_grads_c", "adam_step_c", "clip_grads_c", "narrow_fwd_c", "sum_all_c", "fused_linear_relu", "fused_sgd_step", "fused_sgd_step_py",
    "fused_sgd_step_c",
    "C_AVAILABLE", "c_available",
]
