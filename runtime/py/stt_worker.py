import sys
import os
# Before numpy / torch load their thread pools (see ALVEARE_STT_THREADS below).
os.environ.setdefault("OMP_NUM_THREADS", os.environ.get("ALVEARE_STT_THREADS", "8"))
import json
import time
import ctypes
import numpy as np
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
LIB_PATH = ROOT_DIR / "runtime" / "cpp" / "build" / "libalveare_npu_c.so"

def pack_weight_q4(W: np.ndarray) -> np.ndarray:
    N, K = W.shape
    W_blocks = W.reshape(N, K // 32, 32)
    max_vals = np.max(np.abs(W_blocks), axis=2)
    scales = max_vals / 7.0
    scales[scales == 0.0] = 1.0
    q_blocks = np.clip(np.round(W_blocks / np.expand_dims(scales, axis=2)), -8, 7).astype(np.int32)
    q = q_blocks.reshape(N, K)
    q0 = q[:, 0::2]
    q1 = q[:, 1::2]
    w_q4 = ((q0 & 0x0F) | ((q1 & 0x0F) << 4)).astype(np.uint8)

    packed = np.zeros((N, (K // 32) * 20), dtype=np.uint8)
    for i in range(K // 32):
        packed[:, i*20 : i*20+16] = w_q4[:, i*16 : (i+1)*16]
        sc_f32 = scales[:, i].astype(np.float32)
        sc_u16 = (sc_f32.view(np.uint32) >> 16).astype(np.uint16)
        packed[:, i*20+16] = (sc_u16 & 0xFF).astype(np.uint8)
        packed[:, i*20+17] = ((sc_u16 >> 8) & 0xFF).astype(np.uint8)
    return packed

def init_npu_lib():
    if not LIB_PATH.exists():
        return None
    try:
        lib = ctypes.CDLL(str(LIB_PATH))
        lib.alveare_device_create.restype = ctypes.c_void_p
        lib.alveare_device_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        lib.alveare_device_free.argtypes = [ctypes.c_void_p]
        lib.alveare_device_create_gemv_weight.restype = ctypes.c_uint32
        lib.alveare_device_create_gemv_weight.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
        lib.alveare_device_run_gemv.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p]
        lib.alveare_device_run_gemv_seq.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        lib.alveare_device_has_shape.restype = ctypes.c_int
        lib.alveare_device_has_shape.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        
        # Legacy NPU bindings fallback
        lib.alveare_npu_create_registry.restype = ctypes.c_void_p
        lib.alveare_npu_create_registry.argtypes = [ctypes.c_char_p]
        lib.alveare_npu_free_registry.argtypes = [ctypes.c_void_p]
        lib.alveare_npu_create_gemv_weight.restype = ctypes.c_uint32
        lib.alveare_npu_create_gemv_weight.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
        lib.alveare_npu_run_gemv.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p]
        lib.alveare_npu_run_gemv_seq.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        lib.alveare_npu_has_shape.restype = ctypes.c_int
        lib.alveare_npu_has_shape.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        return lib
    except Exception as e:
        sys.stderr.write(f"[WhisperSTT] Hardware accel lib load failed: {e}\n")
        return None

def main():
    model_id = "openai/whisper-base"
    device = "cpu"
    if len(sys.argv) > 1 and sys.argv[1]:
        model_id = sys.argv[1]
    if len(sys.argv) > 2 and sys.argv[2]:
        device = sys.argv[2].lower()

    # Normalize aliases
    if model_id in ("whisper-base", "openai/whisper-base"):
        model_id = "openai/whisper-base"
    elif model_id in ("whisper-large-v3-turbo", "openai/whisper-large-v3-turbo"):
        model_id = "openai/whisper-large-v3-turbo"
    elif model_id in ("whisper-large-v3", "openai/whisper-large-v3"):
        model_id = "openai/whisper-large-v3"

    # Save real IPC stdout descriptor and redirect sys.stdout to sys.stderr during model load
    ipc_out = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    sys.stdout = sys.stderr

    is_whisper = "whisper" in model_id.lower()
    
    if is_whisper:
        import torch
        import torch.nn as nn
        import torchaudio
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
        
        # More threads than this slows Whisper down a lot on a busy machine (7 s
        # of audio: 25 s with 16 threads, 12 s with 8, measured with load ~20).
        n_threads = int(os.environ.get("ALVEARE_STT_THREADS", "8"))
        torch.set_num_threads(n_threads)
        
        processor = AutoProcessor.from_pretrained(model_id)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, torch_dtype=torch.float32, low_cpu_mem_usage=True)
        model.eval()

        npu_flex = False
        if device == "npu":
            # Flex kernels (kernels/build/whisper-flex): every layer linear and the
            # vocabulary projection on the NPU, the encoder as batched gemm.
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            import whisper_npu
            try:
                npu_flex = whisper_npu.offload_whisper(model, log=lambda m: sys.stderr.write(m + "\n")) > 0
            except Exception as e:
                sys.stderr.write(f"[WhisperSTT] NPU flex offload failed ({e}), trying the old kernels\n")
        if device in ("npu", "gpu") and not npu_flex:
            npu_lib = init_npu_lib()
            manifest_path = ROOT_DIR / "kernels" / "build" / "manifest.json"
            if not manifest_path.exists():
                manifest_path = ROOT_DIR / "kernels" / "build" / "whisper-base" / "manifest.json"
            if npu_lib:
                reg = npu_lib.alveare_device_create(device.encode("utf-8"), str(manifest_path).encode("utf-8") if manifest_path.exists() else None)
                if reg:
                    class FusedQKVNPU(nn.Module):
                        def __init__(self, q_proj: nn.Linear, k_proj: nn.Linear, v_proj: nn.Linear):
                            super().__init__()
                            self.in_features = q_proj.in_features
                            self.out_features = q_proj.out_features * 3
                            self.N = self.out_features
                            self.K = self.in_features
                            
                            W_q = q_proj.weight.detach().float().numpy()
                            W_k = k_proj.weight.detach().float().numpy()
                            W_v = v_proj.weight.detach().float().numpy()
                            W_fused = np.vstack([W_q, W_k, W_v])
                            
                            b_q = q_proj.bias if q_proj.bias is not None else torch.zeros(self.in_features)
                            b_k = k_proj.bias if k_proj.bias is not None else torch.zeros(self.in_features)
                            b_v = v_proj.bias if v_proj.bias is not None else torch.zeros(self.in_features)
                            self.register_buffer("bias", torch.cat([b_q, b_k, b_v]))
                            
                            packed = pack_weight_q4(W_fused)
                            self.wh = npu_lib.alveare_npu_create_gemv_weight(
                                reg, self.N, self.K, packed.ctypes.data_as(ctypes.c_void_p), packed.nbytes
                            )

                        def forward(self, x: torch.Tensor):
                            orig_shape = x.shape
                            x_2d = x.reshape(-1, self.K).contiguous().to(torch.bfloat16)
                            n_tokens = x_2d.shape[0]
                            
                            if n_tokens == 1:
                                y = torch.zeros(self.N, dtype=torch.bfloat16, device=x.device)
                                npu_lib.alveare_npu_run_gemv(reg, self.N, self.K, self.wh, x_2d.data_ptr(), y.data_ptr())
                                out = y.to(x.dtype) + self.bias
                                q, k, v = torch.split(out, self.in_features, dim=-1)
                                return q.reshape(*orig_shape[:-1], self.in_features), k.reshape(*orig_shape[:-1], self.in_features), v.reshape(*orig_shape[:-1], self.in_features)
                            else:
                                y_2d = torch.zeros(n_tokens, self.N, dtype=torch.bfloat16, device=x.device)
                                for i in range(n_tokens):
                                    npu_lib.alveare_npu_run_gemv(reg, self.N, self.K, self.wh, x_2d[i].contiguous().data_ptr(), y_2d[i].data_ptr())
                                out = y_2d.to(x.dtype) + self.bias
                                q, k, v = torch.split(out, self.in_features, dim=-1)
                                return q.reshape(*orig_shape[:-1], self.in_features), k.reshape(*orig_shape[:-1], self.in_features), v.reshape(*orig_shape[:-1], self.in_features)

                    class NPULinear(nn.Module):
                        def __init__(self, linear_layer: nn.Linear):
                            super().__init__()
                            self.in_features = linear_layer.in_features
                            self.out_features = linear_layer.out_features
                            self.bias = linear_layer.bias
                            
                            W_np = linear_layer.weight.detach().float().numpy()
                            self.N = self.out_features
                            self.K = self.in_features
                            packed = pack_weight_q4(W_np)
                            self.wh = npu_lib.alveare_npu_create_gemv_weight(
                                reg, self.N, self.K, packed.ctypes.data_as(ctypes.c_void_p), packed.nbytes
                            )

                        def forward(self, x: torch.Tensor) -> torch.Tensor:
                            orig_shape = x.shape
                            x_2d = x.reshape(-1, self.K).contiguous().to(torch.bfloat16)
                            n_tokens = x_2d.shape[0]
                            
                            if n_tokens == 1:
                                y = torch.zeros(self.N, dtype=torch.bfloat16, device=x.device)
                                npu_lib.alveare_npu_run_gemv(reg, self.N, self.K, self.wh, x_2d.data_ptr(), y.data_ptr())
                                out = y.to(x.dtype).reshape(*orig_shape[:-1], self.N)
                            else:
                                y_2d = torch.zeros(n_tokens, self.N, dtype=torch.bfloat16, device=x.device)
                                for i in range(n_tokens):
                                    npu_lib.alveare_npu_run_gemv(reg, self.N, self.K, self.wh, x_2d[i].contiguous().data_ptr(), y_2d[i].data_ptr())
                                out = y_2d.to(x.dtype).reshape(*orig_shape[:-1], self.N)
                            
                            if self.bias is not None:
                                out = out + self.bias
                            return out

                    converted_count = 0
                    for layer in model.model.decoder.layers:
                        # 1. Fused QKV on NPU for Self-Attention
                        d_m = layer.self_attn.q_proj.out_features
                        if npu_lib.alveare_npu_has_shape(reg, d_m * 3, d_m):
                            layer.self_attn.q_proj = NPULinear(layer.self_attn.q_proj)
                            layer.self_attn.k_proj = NPULinear(layer.self_attn.k_proj)
                            layer.self_attn.v_proj = NPULinear(layer.self_attn.v_proj)
                            converted_count += 3
                        else:
                            for proj_name in ("q_proj", "k_proj", "v_proj"):
                                proj = getattr(layer.self_attn, proj_name)
                                if npu_lib.alveare_npu_has_shape(reg, proj.out_features, proj.in_features):
                                    setattr(layer.self_attn, proj_name, NPULinear(proj))
                                    converted_count += 1
                        
                        if npu_lib.alveare_npu_has_shape(reg, layer.self_attn.out_proj.out_features, layer.self_attn.out_proj.in_features):
                            layer.self_attn.out_proj = NPULinear(layer.self_attn.out_proj)
                            converted_count += 1
                        if npu_lib.alveare_npu_has_shape(reg, layer.encoder_attn.q_proj.out_features, layer.encoder_attn.q_proj.in_features):
                            layer.encoder_attn.q_proj = NPULinear(layer.encoder_attn.q_proj)
                            converted_count += 1
                        if npu_lib.alveare_npu_has_shape(reg, layer.encoder_attn.out_proj.out_features, layer.encoder_attn.out_proj.in_features):
                            layer.encoder_attn.out_proj = NPULinear(layer.encoder_attn.out_proj)
                            converted_count += 1
                        if npu_lib.alveare_npu_has_shape(reg, layer.fc1.out_features, layer.fc1.in_features):
                            layer.fc1 = NPULinear(layer.fc1)
                            converted_count += 1
                        if npu_lib.alveare_npu_has_shape(reg, layer.fc2.out_features, layer.fc2.in_features):
                            layer.fc2 = NPULinear(layer.fc2)
                            converted_count += 1

                    sys.stderr.write(f"[WhisperSTT] Successfully offloaded {converted_count} decoder layers to {device.upper()} hardware acceleration!\n")
    else:
        from funasr import AutoModel
        target_device = "cpu" if device in ("cpu", "npu") else device
        model = AutoModel(model=model_id, hub="hf", device=target_device, disable_update=True)
    
    # Notify parent process that model is loaded and ready
    ipc_out.write("READY\n")
    ipc_out.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            audio_target = req.get("input")
            language = req.get("language", "it")
            if not language or language in ("auto", "unknown"):
                language = "it"
            use_itn = req.get("use_itn", True)
            
            t0 = time.perf_counter()
            raw_text = ""
            detected_lang = language

            if is_whisper:
                import torch
                import torchaudio
                try:
                    import soundfile as sf
                    data, sr = sf.read(audio_target)
                    speech = torch.from_numpy(data).float()
                    if speech.ndim == 1:
                        speech = speech.unsqueeze(0)
                    else:
                        speech = speech.t()
                except Exception:
                    speech, sr = torchaudio.load(audio_target)
                if speech.shape[0] > 1:
                    speech = torch.mean(speech, dim=0, keepdim=True)
                if sr != 16000:
                    speech = torchaudio.functional.resample(speech, sr, 16000)
                speech_np = speech.squeeze(0).numpy()

                rms = float(np.sqrt(np.mean(speech_np ** 2)))
                peak = float(np.max(np.abs(speech_np))) if len(speech_np) > 0 else 0.0

                # Filter audio that is too quiet / ambient noise floor
                if len(speech_np) >= 1200 and rms >= 0.005 and peak >= 0.015:
                    if len(speech_np) < 480000:
                        # Fast log-mel extraction (< 30s): calculate features only on actual frames (<200ms latency)
                        raw_features = processor.feature_extractor(
                            speech_np, sampling_rate=16000, padding=False, return_tensors="pt"
                        ).input_features
                        cur_frames = raw_features.shape[-1]
                        if cur_frames < 3000:
                            input_features = torch.nn.functional.pad(raw_features, (0, 3000 - cur_frames))
                        else:
                            input_features = raw_features[:, :, :3000]
                    else:
                        inputs = processor(speech_np, sampling_rate=16000, return_tensors="pt")
                        input_features = inputs.input_features

                    is_long_form = input_features.shape[-1] > 3000
                    lang = language if language and language not in ("auto", "unknown", "") else "it"
                    model_kwargs = {
                        "max_new_tokens": 440,
                        "language": lang,
                        "task": "transcribe",
                        "do_sample": False,
                        "num_beams": 1,
                        "temperature": 0.0,
                        "return_dict_in_generate": True,
                        "output_scores": False
                    }
                    if is_long_form:
                        model_kwargs["return_timestamps"] = True

                    with torch.no_grad():
                        try:
                            gen_out = model.generate(input_features, condition_on_previous_text=False, **model_kwargs)
                        except (TypeError, ValueError):
                            gen_out = model.generate(input_features, **model_kwargs)
                    
                    # Extract detected language token if auto-detected
                    if language in ("auto", "unknown", "") and hasattr(gen_out, "sequences") and gen_out.sequences.shape[1] > 1:
                        first_tok = gen_out.sequences[0, 1].item()
                        token_str = processor.tokenizer.decode([first_tok]).strip()
                        if token_str.startswith("<|") and token_str.endswith("|>"):
                            detected_lang = token_str[2:-2]
                    elif language and language not in ("auto", "unknown", ""):
                        detected_lang = language

                    raw_text = processor.batch_decode(gen_out.sequences, skip_special_tokens=True)[0].strip()
            else:
                res = model.generate(
                    input=audio_target,
                    cache={},
                    language=language if language != "auto" else "it",
                    use_itn=use_itn
                )
                if res and isinstance(res, list) and len(res) > 0:
                    raw_text = res[0].get("text", "")

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
                
            ipc_out.write(json.dumps({
                "status": "success",
                "raw_text": raw_text,
                "language": detected_lang,
                "latency_ms": round(elapsed_ms, 2)
            }) + "\n")
            ipc_out.flush()
        except Exception as e:
            ipc_out.write(json.dumps({
                "status": "error",
                "error": str(e),
                "raw_text": ""
            }) + "\n")
            ipc_out.flush()

if __name__ == "__main__":
    main()
