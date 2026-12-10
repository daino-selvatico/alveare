#pragma once
#include <string>

namespace alveare {

struct ModelConfig {
    std::string model_type; // "llama", "gemma3", "gemma4", "gemma4-e4b"
    int hidden_size;
    int num_attention_heads;
    int num_key_value_heads;
    int num_hidden_layers;
    int intermediate_size;
    int vocab_size;
    int head_dim;
    int head_dim_global = 512;
    int per_layer_input = 0;
    int shared_kv_layers = 0;
    int sliding_window = 512;
    int sliding_pattern_period = 6;
    int max_position_embeddings = 8192;
    float rms_norm_eps;

    // Gemma-4 global (full-attention) layers: KV heads. The 12B has 1, the
    // 26B-A4B has 2 (GGUF gemma4.attention.head_count_kv per layer).
    int num_key_value_heads_global = 1;

    // Mixture of experts (gemma-4-26B-A4B). 0 experts = dense model. Each MoE
    // layer runs the dense FFN as a shared expert next to the routed experts.
    int num_experts = 0;
    int num_experts_per_tok = 0;
    int moe_intermediate_size = 0;
    bool is_moe() const { return num_experts > 0; }

    bool is_gemma4() const {
        return model_type.find("gemma4") != std::string::npos ||
               model_type.find("gemma-4") != std::string::npos ||
               model_type == "e4b";
    }

    bool is_qwen() const {
        return model_type.find("qwen") != std::string::npos;
    }

    int get_padded_hidden_size() const {
        if (is_gemma4()) {
            return (hidden_size == 3840) ? 4096 : hidden_size;
        }
        if (model_type == "gemma3") {
            return 2048;
        }
        if (is_qwen()) {
            return ((hidden_size + 2047) / 2048) * 2048;
        }
        return hidden_size;
    }

    int get_padded_intermediate_size() const {
        if (is_gemma4()) {
            return (intermediate_size == 15360) ? 16384 : intermediate_size;
        }
        if (model_type == "gemma3") {
            return 8192;
        }
        if (is_qwen()) {
            return ((intermediate_size + 2047) / 2048) * 2048;
        }
        return intermediate_size;
    }
};

ModelConfig load_config(const std::string& path);

} // namespace alveare
