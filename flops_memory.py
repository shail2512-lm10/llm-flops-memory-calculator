# Motivation:

# Why do we need to care about the compute (FLOPs) and memory (GBs) requirement when either training or inference of the LLMs?

# Question: Question: How long would it take to train a 120B parameter model on 15T tokens on 1024 H100s?
# Question: What's the largest model that can you can train on 1024 H100s
# Question: how much of compute will be required at inference? and the number of gpus required?

# H100 specs: https://resources.nvidia.com/en-us-gpu-resources/h100-datasheet-24306
# B200 specs: https://www.primeline-solutions.com/media/categories/server/nach-gpu/nvidia-hgx-h200/nvidia-blackwell-b200-datasheet.pdf

# 1. Parameters
# 2. FLOPs
# 3. Memory

# 1. Embedding Layer:
#     1. Parameters: vocab_size x d_model
#     2. FLOPs: 2 x seq_len x vocab_size x d_model
#     3. Memory: 4 x Parameters (float32)
#                 2 x Parameters (bfloat16)



batch_size = 64
vocab_size = 50000
d_model = 1024
seq_len = 2048
num_layers = 
key_size = 
num_heads = 
groups = 
ffw_size = 
num_experts = 
num_active_experts = 
d_expert = 

## FLOPs counted is for a single batch only. For total mulitply with batch_size

embedding_layer_params = vocab_size * d_model
embedding_layer_flops = 2 * seq_len * vocab_size * d_model
# embedding layer flops only while training during backprop
# no flops during inference becuase its just a lookup table

# ========== (For Single Layer) for all layers multiply with num_layers ===================

## LayerNorm vs RMSNorm (total 2 Normalization: 1 before attention head, 1 before FFN block)
attention_layernorm_params = 2 * 2 * d_model
attention_layernorm_flops = 2 * 7 * seq_len * d_model

attention_rmsnorm_params = 2 * 1 * d_model
attention_rmsnorm_flops = 2 * 4 * seq_len * d_model

## Input Projections
wq_params = d_model * (key_size * num_heads)
query_projection_flops = 2 * seq_len * d_model * (key_size * num_heads)

wk_params = d_model * (key_size * num_heads) / groups
key_projection_flops = 2 * seq_len * d_model * (key_size * num_heads) / groups

wv_params = d_model * (key_size * num_heads) / groups
value_projection_flops = 2 * seq_len * d_model * (key_size * num_heads) / groups

## RoPE FLOPs (Su et al., 2021) (Black et al. 2022)
rope_flops = 0.75 * seq_len * d_model

## SDPA (Scaled Dot Product Attention) FLOPs
qkT_matmul_flops = num_heads * 2 * seq_len * seq_len * key_size
softmax_qkT_flops = num_heads * 3 * seq_len * seq_len
softmax_matmul_v_flops = num_heads * 2 * seq_len * seq_len * key_size

## Output Projection
output_projection_params = (key_size * num_heads) * d_model
output_projections_flops = 2 * seq_len * (key_size * num_heads) * d_model

## MLP

## Dense FFN without Gated Activations (2 FFNs with ffw_size = 4)
ffn_params = 2 * d_model * (ffw_size * d_model)
ffn_flops = 4 * seq_len * d_model * (ffw_size * d_model)

## OR 

## Dense FFN with Gated Activations (3 FFNs with ffw_size = 2.66)
ffn_params = 3 * d_model * (ffw_size * d_model)
ffn_flops = (6 * seq_len * d_model * (ffw_size * d_model)) + (6 * seq_len * (ffw_size * d_model))
# flops for 3 linear layers + swiglu operation)

## OR

## MoE with Gated Activations
routing_layer_params = num_experts * d_model
routing_layer_flops = 2 * seq_len * num_experts * d_model + 3 * seq_len * num_experts
# flops for matmul + softmax

# typically, d_expert = ffw_size for would have been dense gated ffn * d_model / num_active_experts
moe_params = num_experts * 3 * d_model * d_expert
moe_flops = num_active_experts * ((6 * seq_len * d_model * d_expert) + (6 * seq_len * d_expert))
# flops for 3 linar layers + swiglu flops 

# ======================= (Single Layer) Ends ============================

# Final LayerNorm vs RMSNorm
final_layernorm_params = 2 * d_model
final_layernorm_flops = 10 * seq_len * d_model

final_rmsnorm_params = 1 * d_model
final_rmsnorm_flops = 4 * seq_len * d_model

## Logits Layer (De-Embed/Unembed Layer)
logits_param = d_model * vocab_size
logits_flops = 2 * seq_len * d_model * vocab_size


