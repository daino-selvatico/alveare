#include "alveare/config.h"
#include "nlohmann/json.hpp"
#include <fstream>
#include <iostream>

using json = nlohmann::json;

namespace alveare {

ModelConfig load_config(const std::string& path) {
    ModelConfig cfg{};
    std::ifstream f(path);
    if (!f.is_open()) {
        std::cerr << "Warning: could not open " << path << ", using Llama-3.2 defaults\n";
        cfg.model_type = "llama";
        cfg.hidden_size = 2048;
        cfg.intermediate_size = 8192;
        cfg.num_attention_heads = 32;
        cfg.num_key_value_heads = 8;
        cfg.head_dim = 64;
        cfg.num_hidden_layers = 16;
        cfg.vocab_size = 128256;
        cfg.rms_norm_eps = 1e-5f;
        return cfg;
    }

    json j;
    f >> j;

    cfg.model_type = j.value("model_type", "llama");
    cfg.max_position_embeddings = j.value("max_position_embeddings", j.value("max_seq_len", 8192));

    if (cfg.model_type == "gemma3" || cfg.model_type == "gemma-3") {
        cfg.hidden_size = j.value("hidden_size", 1152);
        cfg.intermediate_size = j.value("intermediate_size", 6912);
        cfg.num_attention_heads = j.value("num_attention_heads", 4);
        cfg.num_key_value_heads = j.value("num_key_value_heads", 1);
        cfg.head_dim = j.value("head_dim", 256);
        cfg.num_hidden_layers = j.value("num_hidden_layers", 26);
        cfg.vocab_size = j.value("vocab_size", 262144);
        cfg.rms_norm_eps = 1e-6f;
    } else if (cfg.is_gemma4()) {
        cfg.hidden_size = j.value("hidden_size", 3840);
        cfg.intermediate_size = j.value("intermediate_size", 15360);
        cfg.num_attention_heads = j.value("num_attention_heads", 16);
        cfg.num_key_value_heads = j.value("num_key_value_heads", 8);
        cfg.head_dim = j.value("head_dim", 256);
        cfg.head_dim_global = j.value("head_dim_global", 512);
        cfg.per_layer_input = j.value("per_layer_input", 0);
        cfg.shared_kv_layers = j.value("shared_kv_layers", 0);
        cfg.sliding_window = j.value("sliding_window", (cfg.model_type == "gemma4-e4b" || cfg.model_type == "e4b") ? 512 : 1024);
        cfg.sliding_pattern_period = j.value("sliding_pattern_period", 6);
        cfg.num_hidden_layers = j.value("num_hidden_layers", 48);
        cfg.vocab_size = j.value("vocab_size", 262144);
        cfg.rms_norm_eps = j.value("rms_norm_eps", 1e-6f);
        cfg.num_key_value_heads_global = j.value("num_key_value_heads_global", 1);
        cfg.num_experts = j.value("num_experts", 0);
        cfg.num_experts_per_tok = j.value("num_experts_per_tok", 0);
        cfg.moe_intermediate_size = j.value("moe_intermediate_size", 0);
    } else if (cfg.is_qwen()) {
        cfg.hidden_size = j.value("hidden_size", 5120);
        cfg.intermediate_size = j.value("intermediate_size", 27648);
        cfg.num_attention_heads = j.value("num_attention_heads", 40);
        cfg.num_key_value_heads = j.value("num_key_value_heads", 8);
        cfg.head_dim = j.value("head_dim", 128);
        cfg.num_hidden_layers = j.value("num_hidden_layers", 64);
        cfg.vocab_size = j.value("vocab_size", 152064);
        cfg.rms_norm_eps = j.value("rms_norm_eps", 1e-6f);
    } else {
        cfg.hidden_size = j.value("hidden_size", 2048);
        cfg.intermediate_size = j.value("intermediate_size", 8192);
        cfg.num_attention_heads = j.value("num_attention_heads", 32);
        cfg.num_key_value_heads = j.value("num_key_value_heads", 8);
        cfg.head_dim = j.value("head_dim", 64);
        cfg.num_hidden_layers = j.value("num_hidden_layers", 16);
        cfg.vocab_size = j.value("vocab_size", 128256);
        cfg.rms_norm_eps = 1e-5f;
    }
    
    return cfg;
}

} // namespace alveare
